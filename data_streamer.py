"""
Dataset validation and ORB-SLAM3 associations file generator.

Reads the pre-extracted dataset (rgb.txt, depth.txt, rgb/, depth/) and:
  1. Validates all files are present and non-empty.
  2. Generates an associations file using real float timestamps so that
     CameraTrajectory.txt from ORB-SLAM3 has timestamps that SplaTAM's
     TUMDataset.associate_frames() can match (max_dt=0.08s tolerance).
  3. Optionally simulates real-time playback for observability.
"""

import os
import time
import numpy as np
from pathlib import Path


def _parse_txt(filepath: str) -> np.ndarray:
    """Load a TUM-style index file, skipping comment lines starting with '#'."""
    return np.loadtxt(filepath, dtype=str, comments="#")


class DataStreamer:
    def __init__(self, scene_dir: str, fps: float = 30.0):
        self.scene_dir = Path(scene_dir)
        self.fps = fps

        self._rgb_data: np.ndarray | None = None
        self._depth_data: np.ndarray | None = None

    # ─── Internal loaders ────────────────────────────────────────────────────

    def _load_index_files(self):
        if self._rgb_data is not None:
            return
        rgb_txt = self.scene_dir / "rgb.txt"
        depth_txt = self.scene_dir / "depth.txt"
        self._rgb_data = _parse_txt(str(rgb_txt))
        self._depth_data = _parse_txt(str(depth_txt))
        # Ensure 2D even for single-row files
        if self._rgb_data.ndim == 1:
            self._rgb_data = self._rgb_data[np.newaxis, :]
        if self._depth_data.ndim == 1:
            self._depth_data = self._depth_data[np.newaxis, :]

    # ─── Public API ──────────────────────────────────────────────────────────

    def validate(self) -> dict:
        """
        Check that the scene directory has the expected layout.
        Returns a summary dict. Raises on any missing/empty resource.
        """
        errors = []

        for name in ("rgb.txt", "depth.txt"):
            p = self.scene_dir / name
            if not p.exists():
                errors.append(f"Missing {name}")

        for name in ("rgb", "depth"):
            d = self.scene_dir / name
            if not d.is_dir():
                errors.append(f"Missing {name}/ directory")
            elif not any(d.iterdir()):
                errors.append(f"{name}/ directory is empty")

        if errors:
            raise FileNotFoundError(
                f"Dataset validation failed for {self.scene_dir}:\n  " +
                "\n  ".join(errors)
            )

        self._load_index_files()
        ts_rgb = self._rgb_data[:, 0].astype(np.float64)
        ts_depth = self._depth_data[:, 0].astype(np.float64)

        summary = {
            "n_rgb": len(ts_rgb),
            "n_depth": len(ts_depth),
            "ts_start": float(ts_rgb[0]),
            "ts_end": float(ts_rgb[-1]),
            "duration_s": float(ts_rgb[-1] - ts_rgb[0]),
        }
        return summary

    def generate_associations(self, output_path: str, max_dt: float = 0.08) -> int:
        """
        Generate a 4-column ORB-SLAM3 associations file:
            <rgb_ts> <rgb_rel_path> <depth_ts> <depth_rel_path>

        Uses the real float timestamps from rgb.txt/depth.txt — NOT sequential
        integers — so that CameraTrajectory.txt timestamps align with what
        TUMDataset.associate_frames() expects (max_dt=0.08s tolerance).

        Matching strategy: for each RGB frame find the nearest depth frame
        within max_dt seconds, mirroring TUMDataset.associate_frames() exactly.

        Returns the number of matched pairs written.
        """
        self._load_index_files()

        ts_rgb = self._rgb_data[:, 0].astype(np.float64)
        paths_rgb = self._rgb_data[:, 1]
        ts_depth = self._depth_data[:, 0].astype(np.float64)
        paths_depth = self._depth_data[:, 1]

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        count = 0
        with open(output_path, "w") as f:
            for i, (t_rgb, p_rgb) in enumerate(zip(ts_rgb, paths_rgb)):
                j = int(np.argmin(np.abs(ts_depth - t_rgb)))
                if np.abs(ts_depth[j] - t_rgb) <= max_dt:
                    f.write(f"{t_rgb} {p_rgb} {ts_depth[j]} {paths_depth[j]}\n")
                    count += 1

        return count

    def simulate_stream(self, associations_path: str, realtime: bool = True):
        """
        Generator that yields (timestamp, rgb_rel_path, depth_rel_path) for each
        frame in the associations file.

        If realtime=True, sleeps between frames to honour original timing.
        Prints a per-frame line so you can watch the stream progress.
        """
        pairs = self._load_associations(associations_path)
        if not pairs:
            return

        t0_data = pairs[0][0]
        t0_wall = time.monotonic()
        prev_ts = t0_data

        for i, (ts, rgb_rel, depth_rel) in enumerate(pairs):
            if realtime:
                target_wall = t0_wall + (ts - t0_data)
                sleep_secs = target_wall - time.monotonic()
                if sleep_secs > 0:
                    time.sleep(sleep_secs)

            elapsed_wall = time.monotonic() - t0_wall
            dt_ms = (ts - prev_ts) * 1000.0
            print(
                f"[{i:05d}] t={ts:.6f}  dt={dt_ms:6.1f}ms  "
                f"wall={elapsed_wall:7.1f}s  {os.path.basename(rgb_rel)}"
            )
            yield ts, rgb_rel, depth_rel
            prev_ts = ts

    def report(self) -> None:
        """Print a concise summary of the dataset."""
        self._load_index_files()
        ts_rgb = self._rgb_data[:, 0].astype(np.float64)
        ts_depth = self._depth_data[:, 0].astype(np.float64)
        duration = ts_rgb[-1] - ts_rgb[0]
        effective_fps = (len(ts_rgb) - 1) / duration if duration > 0 else 0

        print(f"  Scene dir : {self.scene_dir}")
        print(f"  RGB frames: {len(ts_rgb)}")
        print(f"  Depth frames: {len(ts_depth)}")
        print(f"  Duration  : {duration:.2f}s  ({effective_fps:.1f} fps effective)")
        print(f"  TS range  : [{ts_rgb[0]:.6f}, {ts_rgb[-1]:.6f}]")

    # ─── Helpers ─────────────────────────────────────────────────────────────

    def _load_associations(self, associations_path: str) -> list[tuple]:
        """Parse associations file into list of (timestamp, rgb_path, depth_path)."""
        pairs = []
        with open(associations_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    pairs.append((float(parts[0]), parts[1], parts[3] if len(parts) >= 4 else ""))
        return pairs

"""
Integrated SLAM Pipeline — ORB-SLAM3 (frontend) + SplaTAM (backend).

Usage:
    python pipeline.py --scene run1
    python pipeline.py --scene corridor_loop --no-viewer
    python pipeline.py --scene run1 --skip-orbslam          # SplaTAM only (needs existing groundtruth.txt)
    python pipeline.py --scene run1 --skip-splatam          # ORB-SLAM3 only
    python pipeline.py --scene run1 --skip-orbslam --skip-splatam  # dataset validation only
    python pipeline.py --scene run1 --realtime-stream        # show frame-by-frame timing before running

Pipeline steps:
    1. DataStreamer: validate dataset, generate associations.txt with real float timestamps
    2. ORB-SLAM3:   run rgbd_tum binary → CameraTrajectory.txt → groundtruth.txt
    3. SplaTAM:     run in use_gt_poses=True mode using groundtruth.txt
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

from data_streamer import DataStreamer
from run_orbslam import run_orbslam
from run_splatam import run_splatam


# ─── Config loading ──────────────────────────────────────────────────────────

def _load_config(config_path: str) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return cfg


def _resolve(cfg: dict) -> dict:
    """
    Expand {integrated_root} and {data_root} placeholders in all string values.
    Works recursively on nested dicts.
    """
    integrated_root = cfg.get("integrated_root", "")
    data_root       = cfg.get("data_root", "")

    def expand(obj):
        if isinstance(obj, str):
            return (
                obj
                .replace("{integrated_root}", integrated_root)
                .replace("{data_root}", data_root)
            )
        if isinstance(obj, dict):
            return {k: expand(v) for k, v in obj.items()}
        return obj

    return expand(cfg)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="ORB-SLAM3 + SplaTAM integrated SLAM pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Pipeline steps:")[1] if "Pipeline steps:" in __doc__ else "",
    )
    parser.add_argument(
        "--scene", required=True,
        help="Scene name matching a subdirectory in data/cmu_custom/ (e.g. run1, run2, corridor_loop)",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).parent / "configs" / "pipeline_config.yaml"),
        help="Path to pipeline_config.yaml (default: configs/pipeline_config.yaml)",
    )
    parser.add_argument(
        "--skip-orbslam", action="store_true",
        help="Skip ORB-SLAM3. Requires an existing groundtruth.txt in the scene directory.",
    )
    parser.add_argument(
        "--skip-splatam", action="store_true",
        help="Run ORB-SLAM3 only; skip SplaTAM mapping.",
    )
    parser.add_argument(
        "--realtime-stream", action="store_true",
        help="Before running, simulate real-time playback printing per-frame timing.",
    )
    parser.add_argument(
        "--no-viewer", action="store_true",
        help="Run ORB-SLAM3 headless using xvfb-run (no Pangolin window).",
    )
    args = parser.parse_args()

    # ── Load and resolve config ───────────────────────────────────────────────
    cfg_raw = _load_config(args.config)
    cfg = _resolve(cfg_raw)
    cfg["data"]["scene"] = args.scene  # CLI overrides default scene

    integrated_root = cfg["integrated_root"]
    scene_name      = cfg["data"]["scene"]
    data_basedir    = cfg["data"]["basedir"]
    scene_dir       = str(Path(data_basedir) / scene_name)

    # Per-run output directory (timestamped so runs don't overwrite each other)
    run_ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_label = f"{scene_name}_{run_ts}"
    run_output_dir = str(Path(cfg["output"]["base_dir"]) / run_label)
    Path(run_output_dir).mkdir(parents=True, exist_ok=True)

    print(f"\n{'#'*60}")
    print(f"  Integrated SLAM Pipeline")
    print(f"  Scene     : {scene_name}")
    print(f"  Scene dir : {scene_dir}")
    print(f"  Run output: {run_output_dir}")
    print(f"{'#'*60}\n")

    # ── Step 1: Data validation + associations ────────────────────────────────
    print(f"[Step 1/3] Dataset validation + associations generation")
    streamer = DataStreamer(scene_dir)

    summary = streamer.validate()
    print(f"  Dataset valid:")
    streamer.report()

    associations_file = str(Path(run_output_dir) / "associations.txt")
    n_pairs = streamer.generate_associations(associations_file)
    print(f"  Wrote {n_pairs} associations → {associations_file}")

    if args.realtime_stream:
        print(f"\n  [Stream simulation — Ctrl+C to skip]")
        try:
            for _ in streamer.simulate_stream(associations_file, realtime=True):
                pass
        except KeyboardInterrupt:
            print("\n  [Stream simulation interrupted]")

    print(f"[Step 1/3] Done\n")

    # ── Step 2: ORB-SLAM3 ─────────────────────────────────────────────────────
    if not args.skip_orbslam:
        print(f"[Step 2/3] ORB-SLAM3 frontend")
        groundtruth_path = run_orbslam(
            binary=cfg["orbslam"]["binary"],
            vocabulary=cfg["orbslam"]["vocabulary"],
            settings_yaml=cfg["orbslam"]["settings_yaml"],
            scene_dir=scene_dir,
            associations_file=associations_file,
            run_output_dir=run_output_dir,
            lib_dir=cfg["orbslam"]["lib_dir"],
            viewer=not args.no_viewer,
        )
        print(f"[Step 2/3] Done — groundtruth.txt: {groundtruth_path}\n")
    else:
        groundtruth_path = Path(scene_dir) / "groundtruth.txt"
        if not groundtruth_path.exists():
            print(
                f"[Step 2/3] SKIPPED — but groundtruth.txt not found at {groundtruth_path}.\n"
                f"           Run without --skip-orbslam first, or place the file manually."
            )
            if not args.skip_splatam:
                sys.exit(1)
        else:
            print(f"[Step 2/3] SKIPPED — using existing groundtruth.txt: {groundtruth_path}\n")

    # ── Step 3: SplaTAM mapping ───────────────────────────────────────────────
    if not args.skip_splatam:
        print(f"[Step 3/3] SplaTAM backend (mapping-only, use_gt_poses=True)")
        run_splatam(
            splatam_script=cfg["splatam"]["script"],
            splatam_package_root=cfg["splatam"]["package_root"],
            config_path=cfg["splatam"]["config"],
            scene_name=scene_name,
            basedir=data_basedir,
            workdir=run_output_dir,
            data_cfg_path=cfg["splatam"]["data_cfg"],
        )
        print(f"[Step 3/3] Done\n")
    else:
        print(f"[Step 3/3] SKIPPED\n")

    print(f"{'#'*60}")
    print(f"  Pipeline complete.")
    print(f"  Run output : {run_output_dir}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()

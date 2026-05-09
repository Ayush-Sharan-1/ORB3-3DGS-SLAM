"""
ORB-SLAM3 subprocess wrapper.

Runs the rgbd_tum binary against a pre-extracted dataset, then converts the
output CameraTrajectory.txt into a groundtruth.txt that SplaTAM's TUMDataset
can ingest (exactly one header line, so skiprows=1 works correctly).

Pose convention note:
  SaveTrajectoryTUM writes camera-to-world (c2w) poses.
  SplaTAM's load_poses() reads them as c2w then inverts to w2c internally
  (gt_w2c = torch.linalg.inv(gt_pose) in splatam.py line ~657).
  No manual inversion is needed here.
"""

import os
import subprocess
import sys
from pathlib import Path


def run_orbslam(
    binary: str,
    vocabulary: str,
    settings_yaml: str,
    scene_dir: str,
    associations_file: str,
    run_output_dir: str,
    lib_dir: str,
    viewer: bool = True,
) -> Path:
    """
    Run the ORB-SLAM3 rgbd_tum binary and convert its trajectory output.

    The binary writes CameraTrajectory.txt to its working directory (run_output_dir).
    After it exits, convert_trajectory() copies it to <scene_dir>/groundtruth.txt
    with exactly one header line prepended.

    Args:
        binary:            Path to the rgbd_tum executable.
        vocabulary:        Path to ORBvoc.txt.
        settings_yaml:     Path to camera settings YAML.
        scene_dir:         Dataset sequence directory (contains rgb/, depth/, rgb.txt, depth.txt).
        associations_file: Path to the 4-column associations file.
        run_output_dir:    Directory where CameraTrajectory.txt will be written.
        lib_dir:           Directory containing libORB_SLAM3.so, libDBoW2.so, libg2o.so.
        viewer:            If False, prepend xvfb-run -a for headless execution.

    Returns:
        Path to the written groundtruth.txt inside scene_dir.

    Raises:
        FileNotFoundError: If binary/vocab/settings/associations don't exist, or if
                           CameraTrajectory.txt is not found after the run.
        subprocess.CalledProcessError: If the binary exits with a non-zero code.
    """
    for label, path in [
        ("binary", binary),
        ("vocabulary", vocabulary),
        ("settings_yaml", settings_yaml),
        ("associations_file", associations_file),
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"ORB-SLAM3 {label} not found: {path}")

    Path(run_output_dir).mkdir(parents=True, exist_ok=True)

    cmd = [binary, vocabulary, settings_yaml, scene_dir, associations_file]
    if not viewer:
        cmd = ["xvfb-run", "-a"] + cmd

    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{existing_ld}" if existing_ld else lib_dir

    print(f"\n{'='*60}")
    print(f"[ORB-SLAM3] Starting  {'(headless)' if not viewer else '(with viewer)'}")
    print(f"[ORB-SLAM3] Binary   : {binary}")
    print(f"[ORB-SLAM3] Vocab    : {vocabulary}")
    print(f"[ORB-SLAM3] Settings : {settings_yaml}")
    print(f"[ORB-SLAM3] Scene    : {scene_dir}")
    print(f"[ORB-SLAM3] Assoc    : {associations_file}")
    print(f"[ORB-SLAM3] Output   : {run_output_dir}")
    print(f"{'='*60}\n")

    proc = subprocess.Popen(
        cmd,
        cwd=str(run_output_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    for line in proc.stdout:
        print(f"[ORB-SLAM3] {line}", end="", flush=True)

    proc.wait()

    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)

    trajectory_path = Path(run_output_dir) / "CameraTrajectory.txt"
    if not trajectory_path.exists():
        raise FileNotFoundError(
            f"CameraTrajectory.txt not found in {run_output_dir} after ORB-SLAM3 run. "
            "This can happen if tracking never initialised (check ORB-SLAM3 output above)."
        )

    groundtruth_path = Path(scene_dir) / "groundtruth.txt"
    n_poses = convert_trajectory(trajectory_path, groundtruth_path)

    print(f"\n[ORB-SLAM3] Done. {n_poses} poses written to {groundtruth_path}")
    return groundtruth_path


def convert_trajectory(src: Path, dst: Path) -> int:
    """
    Convert CameraTrajectory.txt to groundtruth.txt.

    TUMDataset.load_poses() calls parse_list(pose_file, skiprows=1), which
    skips exactly one line. We prepend exactly one comment header so the data
    starts on line 2.

    Format in:  <timestamp> tx ty tz qx qy qz qw  (no header, c2w poses)
    Format out: # <header>\n<timestamp> tx ty tz qx qy qz qw\n...

    Returns the number of pose lines written.
    """
    count = 0
    with open(src) as fin, open(dst, "w") as fout:
        fout.write("# ground truth trajectory (ORB-SLAM3 CameraTrajectory)\n")
        for line in fin:
            line = line.strip()
            if line and not line.startswith("#"):
                fout.write(line + "\n")
                count += 1
    return count


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run ORB-SLAM3 standalone")
    parser.add_argument("--binary",       required=True)
    parser.add_argument("--vocabulary",   required=True)
    parser.add_argument("--settings",     required=True)
    parser.add_argument("--scene-dir",    required=True)
    parser.add_argument("--associations", required=True)
    parser.add_argument("--output-dir",   required=True)
    parser.add_argument("--lib-dir",      required=True)
    parser.add_argument("--no-viewer",    action="store_true")
    args = parser.parse_args()

    gt_path = run_orbslam(
        binary=args.binary,
        vocabulary=args.vocabulary,
        settings_yaml=args.settings,
        scene_dir=args.scene_dir,
        associations_file=args.associations,
        run_output_dir=args.output_dir,
        lib_dir=args.lib_dir,
        viewer=not args.no_viewer,
    )
    print(f"groundtruth.txt: {gt_path}")

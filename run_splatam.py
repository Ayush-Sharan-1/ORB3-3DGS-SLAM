"""
SplaTAM subprocess launcher — mapping-only mode using ORB-SLAM3 ground-truth poses.

The splatam_integrated.py config reads runtime parameters from environment
variables set here, avoiding any hardcoded paths inside the config file.

PYTHONPATH is set to include the splatam/ package root so that splatam.py's
`sys.path.insert(0, _BASE_DIR)` resolves datasets/, utils/, etc. correctly.
_BASE_DIR is computed by splatam.py as the parent of its scripts/ directory,
which resolves to our splatam/ directory — so imports are self-consistent.
"""

import os
import subprocess
import sys
from pathlib import Path


def run_splatam(
    splatam_script: str,
    splatam_package_root: str,
    config_path: str,
    scene_name: str,
    basedir: str,
    workdir: str,
    data_cfg_path: str,
) -> None:
    """
    Launch SplaTAM in ground-truth-poses mode (use_gt_poses=True).

    splatam_integrated.py reads the following env vars:
        SPLATAM_SCENE    — scene name (e.g. "run1")
        SPLATAM_BASEDIR  — path to data/cmu_custom/
        SPLATAM_WORKDIR  — output directory for this run
        SPLATAM_DATA_CFG — path to zed2i_640x360.yaml

    Args:
        splatam_script:      Absolute path to splatam/scripts/splatam.py.
        splatam_package_root: Absolute path to splatam/ — prepended to PYTHONPATH.
        config_path:         Absolute path to configs/splatam_integrated.py.
        scene_name:          Dataset scene name (e.g. "run1").
        basedir:             Absolute path to the dataset base directory.
        workdir:             Absolute path to the per-run output directory.
        data_cfg_path:       Absolute path to zed2i_640x360.yaml.

    Raises:
        FileNotFoundError: If groundtruth.txt is missing in the scene directory
                           (ORB-SLAM3 must run first).
        subprocess.CalledProcessError: If splatam.py exits non-zero.
    """
    groundtruth = Path(basedir) / scene_name / "groundtruth.txt"
    if not groundtruth.exists():
        raise FileNotFoundError(
            f"groundtruth.txt not found: {groundtruth}\n"
            "Run ORB-SLAM3 first (pipeline.py step 2) before launching SplaTAM."
        )

    for label, path in [
        ("splatam_script", splatam_script),
        ("config_path", config_path),
        ("data_cfg_path", data_cfg_path),
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"SplaTAM {label} not found: {path}")

    env = os.environ.copy()
    env["SPLATAM_SCENE"]    = scene_name
    env["SPLATAM_BASEDIR"]  = str(basedir)
    env["SPLATAM_WORKDIR"]  = str(workdir)
    env["SPLATAM_DATA_CFG"] = str(data_cfg_path)

    existing_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{splatam_package_root}:{existing_pypath}"
        if existing_pypath
        else splatam_package_root
    )

    print(f"\n{'='*60}")
    print(f"[SplaTAM] Starting  (use_gt_poses=True — ORB-SLAM3 trajectory)")
    print(f"[SplaTAM] Script   : {splatam_script}")
    print(f"[SplaTAM] Config   : {config_path}")
    print(f"[SplaTAM] Scene    : {scene_name}")
    print(f"[SplaTAM] Basedir  : {basedir}")
    print(f"[SplaTAM] Workdir  : {workdir}")
    print(f"[SplaTAM] GT poses : {groundtruth}")
    print(f"{'='*60}\n")

    cmd = [sys.executable, splatam_script, config_path]

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    for line in proc.stdout:
        print(f"[SplaTAM] {line}", end="", flush=True)

    proc.wait()

    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)

    print(f"\n[SplaTAM] Done. Results written to {workdir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run SplaTAM standalone (gt-poses mode)")
    parser.add_argument("--splatam-script",    required=True)
    parser.add_argument("--package-root",      required=True)
    parser.add_argument("--config",            required=True)
    parser.add_argument("--scene",             required=True)
    parser.add_argument("--basedir",           required=True)
    parser.add_argument("--workdir",           required=True)
    parser.add_argument("--data-cfg",          required=True)
    args = parser.parse_args()

    run_splatam(
        splatam_script=args.splatam_script,
        splatam_package_root=args.package_root,
        config_path=args.config,
        scene_name=args.scene,
        basedir=args.basedir,
        workdir=args.workdir,
        data_cfg_path=args.data_cfg,
    )

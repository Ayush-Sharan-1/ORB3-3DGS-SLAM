# Hybridizing ORB-SLAM3 and 3D Gaussian Splatting for Robust Mapping and Tracking

**Authors:** Aman Tambi, Ayush Sharan, Dhruv Dange, Kaushik Chavali, Kushal Agarwal
Robotics Institute, Carnegie Mellon University

---

## Overview

Simultaneous Localization and Mapping (SLAM) is a cornerstone of autonomous robotic navigation. Traditional discrete representations (voxel grids, OctoMaps) capture geometry but lack high-fidelity visual detail. 3D Gaussian Splatting (3DGS) offers continuous, photorealistic scene reconstruction but is fragile in geometrically degenerate environments — particularly long, textureless indoor corridors where photometric optimization falls into local minima.

This pipeline presents a **hybrid, decoupled SLAM architecture** that combines the strengths of both approaches:

- **ORB-SLAM3** serves as the robust frontend, using feature-based tracking (ORB descriptors + Bag-of-Words place recognition) to produce accurate camera trajectories even through sharp turns, feature-poor walls, and tracking loss events. Its Atlas multi-map system allows it to recover from tracking failures and merge sub-maps on loop closure.
- **SplaTAM** serves as the dense mapping backend, building a continuous 3D Gaussian scene representation from the RGB-D stream. By injecting ORB-SLAM3's pre-computed poses as ground truth (`use_gt_poses=True`), SplaTAM bypasses its own fragile photometric tracking and dedicates all compute to high-fidelity map optimization.

### Why Decouple?

Native GS-SLAM systems assume alternating tracking and mapping steps provide a good approximation of full SLAM. In corridor environments this assumption breaks: textureless walls and concentrated specular lighting starve the photometric loss of gradient signal. The camera pose optimizer routinely converges to incorrect local minima (e.g., facing a side door instead of down the corridor), causing a runaway failure cascade via the constant-velocity initialization model.

ORB-SLAM3 is immune to this — ORB features work on edges and corners, not photometric gradients. The hybrid architecture exploits this: feature-based tracking provides the unambiguous pose signal that the Gaussian backend needs.

### Results on NSH Corridor (CMU, 48 m loop)

| Method | avg PSNR | ATE (cm) |
|--------|----------|----------|
| Native GS-SLAM | 18.93 | 306.75 |
| **GS + ORB-SLAM3 (Ours)** | **25.13** | **32** |

ORB-SLAM3 alone achieved a final RMS trajectory error of **0.32 m** over the 48 m corridor loop, successfully triggering loop closure after a mid-run tracking failure.

---

## Repository Layout

```
Integrated-Pipeline/
├── pipeline.py               # Main entry point — orchestrates all steps
├── data_streamer.py          # Dataset validation + associations file generation
├── run_orbslam.py            # ORB-SLAM3 subprocess wrapper + trajectory conversion
├── run_splatam.py            # SplaTAM launcher (use_gt_poses=True)
│
├── configs/
│   ├── pipeline_config.yaml  # All paths and parameters in one place
│   ├── splatam_integrated.py # SplaTAM config (use_gt_poses=True, no WandB)
│   └── zed2i_640x360.yaml    # GradSLAM camera config for ZED 2i at 640×360
│
├── orb_slam3/
│   ├── bin/rgbd_tum          # Compiled ORB-SLAM3 RGB-D binary
│   ├── lib/                  # libORB_SLAM3.so, libDBoW2.so, libg2o.so
│   ├── vocabulary/ORBvoc.txt # ORB visual vocabulary (~139 MB)
│   └── settings/zed2i.yaml   # Camera calibration for ZED 2i
│
└── splatam/
    ├── scripts/splatam.py    # SplaTAM main script
    ├── datasets/             # GradSLAM dataset loaders (TUM format)
    ├── utils/                # Gaussian splatting helpers
    └── viz_scripts/          # Visualization utilities
```

---

## Pipeline Architecture

```
Pre-recorded ZED 2i RGB-D dataset
           │
           ▼
  [data_streamer.py]
  Validate rgb/, depth/, rgb.txt, depth.txt
  Generate associations.txt (real float timestamps)
           │
           ▼
  [ORB-SLAM3 — run_orbslam.py]
  Feature extraction, tracking, loop closure
  → CameraTrajectory.txt  (camera-to-world, TUM format)
  → groundtruth.txt       (written to scene directory)
           │
           ▼
  [SplaTAM — run_splatam.py]
  use_gt_poses=True: inject ORB-SLAM3 poses directly
  Skip photometric tracking → pure Gaussian map optimization
  → Dense 3D Gaussian map + rendered RGB/depth
```

---

## Installation

### System Requirements

- Ubuntu 20.04 / 22.04
- NVIDIA GPU with CUDA (tested on CUDA 11.x / 12.x)
- Display or virtual framebuffer (for ORB-SLAM3 Pangolin viewer; use `--no-viewer` + `xvfb-run` otherwise)

### System Dependencies

```bash
# OpenCV 4.2 (required by the ORB-SLAM3 binary)
sudo apt install libopencv-dev

# Pangolin (ORB-SLAM3 viewer)
sudo apt install libglew-dev libgl1-mesa-dev
# Build Pangolin from source if not available:
# https://github.com/stevenlovegrove/Pangolin

# Virtual framebuffer (for headless / --no-viewer mode)
sudo apt install xvfb
```

### Python Dependencies (SplaTAM)

```bash
# Create environment (conda recommended)
conda create -n slam-pipeline python=3.10
conda activate slam-pipeline

# PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# SplaTAM dependencies
pip install tqdm Pillow opencv-python imageio matplotlib kornia natsort pyyaml \
            lpips open3d==0.16.0 torchmetrics pytorch-msssim plyfile==0.8.1

# Differentiable Gaussian rasterizer (required for SplaTAM mapping)
pip install git+https://github.com/JonathonLuiten/diff-gaussian-rasterization-w-depth.git@cb65e4b86bc3bd8ed42174b72a62e8d3a3a71110

# PyYAML (for pipeline config)
pip install pyyaml
```

---

## Data Preparation

The pipeline expects data extracted from ROS2 bags recorded with a ZED 2i stereo camera. Extract your bag using `ORB3_custom/rosbag2dataset.py`:

```bash
cd ../ORB3_custom
python3 rosbag2dataset.py /path/to/your/bag.db3 run1 \
    --output_base /path/to/data/cmu_custom
```

This produces the expected layout:

```
data/cmu_custom/run1/
├── rgb/           # PNG color frames
├── depth/         # 16-bit PNG depth frames (scale = 1250 → meters)
├── rgb.txt        # timestamp  rgb/frame_XXXXX.png
└── depth.txt      # timestamp  depth/frame_XXXXX.png
```

Update `configs/pipeline_config.yaml` to point `data_root` at your data directory if it differs from the default (`/home/ayush/Git/Slam project/data/cmu_custom`).

---

## Usage

All commands are run from the `Integrated-Pipeline/` directory.

### Full pipeline (ORB-SLAM3 → SplaTAM)

```bash
python3 pipeline.py --scene run1
```

### Headless (no display / server)

```bash
python3 pipeline.py --scene run1 --no-viewer
```

### ORB-SLAM3 only (skip SplaTAM)

Useful for inspecting the trajectory before committing to the full mapping run.

```bash
python3 pipeline.py --scene run1 --skip-splatam
```

### SplaTAM only (skip ORB-SLAM3)

Requires an existing `groundtruth.txt` in the scene directory from a previous run.

```bash
python3 pipeline.py --scene run1 --skip-orbslam
```

### Dataset validation only

Checks that all required files exist and prints frame counts / timestamp ranges.

```bash
python3 pipeline.py --scene run1 --skip-orbslam --skip-splatam
```

### Simulate real-time stream before running

Prints per-frame timing (respecting original timestamps) before handing off to ORB-SLAM3.

```bash
python3 pipeline.py --scene run1 --realtime-stream
```

### All flags

```
--scene           Scene name (subdirectory under data_root, e.g. run1, run2, corridor_loop)
--config          Path to pipeline_config.yaml  [default: configs/pipeline_config.yaml]
--skip-orbslam    Skip ORB-SLAM3; use existing groundtruth.txt
--skip-splatam    Skip SplaTAM; stop after ORB-SLAM3
--realtime-stream Show frame-by-frame timing simulation before running
--no-viewer       Run ORB-SLAM3 headless via xvfb-run (no Pangolin window)
```

---

## Configuration

All paths and tunable parameters live in `configs/pipeline_config.yaml`. The most common things to change:

| Key | Default | Description |
|-----|---------|-------------|
| `integrated_root` | `/home/ayush/Git/Slam project/Integrated-Pipeline` | Absolute path to this directory |
| `data_root` | `/home/ayush/Git/Slam project/data/cmu_custom` | Parent of your scene directories |
| `data.scene` | `run1` | Default scene (overridden by `--scene`) |

SplaTAM mapping parameters (iterations, keyframe window, resolution) are in `configs/splatam_integrated.py`.

---

## Output

Each run creates a timestamped directory under `output/`:

```
output/run1_20260509_120000/
├── associations.txt       # Frame pairs fed to ORB-SLAM3
├── CameraTrajectory.txt   # Raw ORB-SLAM3 output (c2w, TUM format)
├── KeyFrameTrajectory.txt # Keyframe-only trajectory
└── <scene>_integrated_seed0/   # SplaTAM experiment output
    ├── params.npz         # Final Gaussian map parameters
    └── eval/              # Rendered images, metrics
```

`groundtruth.txt` is also written into the scene directory (`data/cmu_custom/<scene>/groundtruth.txt`) so it persists across runs and can be reused with `--skip-orbslam`.

---

## Limitations and Known Issues

- **Local consistency degradation:** Enforcing ORB-SLAM3 poses as rigid ground truth can cause local Gaussian inconsistency in later trajectory segments where the corridor geometry provides insufficient multi-view overlap for the photometric loss to converge.
- **External system libraries:** The `rgbd_tum` binary requires system-installed OpenCV 4.2 and Pangolin. These are not bundled — install via the system dependency instructions above.
- **Viewer requirement:** ORB-SLAM3 is compiled with Pangolin viewer enabled. Use `--no-viewer` (requires `xvfb`) for headless environments.
- **Single-scene per run:** Each `pipeline.py` invocation processes one scene. Run separately for `run1`, `run2`, `corridor_loop`.

---

## References

1. C. Campos et al., "ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial, and Multimap SLAM," *IEEE Trans. Robot.*, 2021.
2. N. Keetha et al., "SplaTAM: Splat, Track & Map 3D Gaussians for Dense RGB-D SLAM," *CVPR*, 2024.
3. M. Li et al., "SGS-SLAM: Semantic Gaussian Splatting for Neural Dense SLAM," *ECCV*, 2024.

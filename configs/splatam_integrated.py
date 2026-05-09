import os

# Paths injected at runtime by run_splatam.py via environment variables.
# This avoids hardcoded paths and lets the orchestrator control where data lives.
scene_name = os.environ.get("SPLATAM_SCENE", "run1")
basedir    = os.environ.get("SPLATAM_BASEDIR", "")
workdir    = os.environ.get("SPLATAM_WORKDIR", "")
data_cfg   = os.environ.get("SPLATAM_DATA_CFG", "")

if not basedir or not workdir or not data_cfg:
    raise RuntimeError(
        "splatam_integrated.py requires SPLATAM_BASEDIR, SPLATAM_WORKDIR, and "
        "SPLATAM_DATA_CFG environment variables. Run via pipeline.py or run_splatam.py."
    )

seed = 0
map_every = 1
keyframe_every = 5
mapping_window_size = 24
mapping_iters = 60  # doubled vs stock 30 — no tracking overhead per frame
scene_radius_depth_ratio = 2

group_name = "Integrated"
run_name = f"{scene_name}_integrated_seed{seed}"

config = dict(
    workdir=workdir,
    run_name=run_name,
    seed=seed,
    primary_device="cuda:0",
    map_every=map_every,
    keyframe_every=keyframe_every,
    mapping_window_size=mapping_window_size,
    report_global_progress_every=500,
    eval_every=500,
    scene_radius_depth_ratio=scene_radius_depth_ratio,
    mean_sq_dist_method="projective",
    gaussian_distribution="anisotropic",
    report_iter_progress=False,
    load_checkpoint=False,
    checkpoint_time_idx=0,
    save_checkpoints=True,
    checkpoint_interval=100,
    use_wandb=False,  # no WandB dependency for integrated runs
    data=dict(
        basedir=basedir,
        gradslam_data_cfg=data_cfg,
        sequence=scene_name,
        desired_image_height=180,
        desired_image_width=320,
        start=0,
        end=-1,
        stride=1,
        num_frames=-1,
    ),
    tracking=dict(
        use_gt_poses=True,  # skip photometric tracking; use ORB-SLAM3 poses from groundtruth.txt
        forward_prop=True,
        num_iters=200,
        use_sil_for_loss=True,
        sil_thres=0.99,
        use_l1=True,
        ignore_outlier_depth_loss=False,
        use_uncertainty_for_loss_mask=False,
        use_uncertainty_for_loss=False,
        use_chamfer=False,
        loss_weights=dict(im=0.5, depth=1.0),
        lrs=dict(
            means3D=0.0,
            rgb_colors=0.0,
            unnorm_rotations=0.0,
            logit_opacities=0.0,
            log_scales=0.0,
            cam_unnorm_rots=0.002,
            cam_trans=0.002,
        ),
    ),
    mapping=dict(
        num_iters=mapping_iters,
        add_new_gaussians=True,
        sil_thres=0.5,
        use_l1=True,
        use_sil_for_loss=False,
        ignore_outlier_depth_loss=False,
        use_uncertainty_for_loss_mask=False,
        use_uncertainty_for_loss=False,
        use_chamfer=False,
        loss_weights=dict(im=0.5, depth=1.0),
        lrs=dict(
            means3D=0.0001,
            rgb_colors=0.0025,
            unnorm_rotations=0.001,
            logit_opacities=0.05,
            log_scales=0.001,
            cam_unnorm_rots=0.0,  # poses frozen — ORB-SLAM3 is ground truth
            cam_trans=0.0,
        ),
        prune_gaussians=True,
        pruning_dict=dict(
            start_after=0,
            remove_big_after=0,
            stop_after=20,
            prune_every=20,
            removal_opacity_threshold=0.005,
            final_removal_opacity_threshold=0.005,
            reset_opacities=False,
            reset_opacities_every=500,
        ),
        use_gaussian_splatting_densification=False,
        densify_dict=dict(
            start_after=500,
            remove_big_after=3000,
            stop_after=5000,
            densify_every=100,
            grad_thresh=0.0002,
            num_to_split_into=2,
            removal_opacity_threshold=0.005,
            final_removal_opacity_threshold=0.005,
            reset_opacities_every=3000,
        ),
    ),
    viz=dict(
        render_mode='color',
        offset_first_viz_cam=True,
        show_sil=False,
        visualize_cams=True,
        viz_w=600,
        viz_h=340,
        viz_near=0.01,
        viz_far=100.0,
        view_scale=2,
        viz_fps=5,
        enter_interactive_post_online=False,
    ),
)

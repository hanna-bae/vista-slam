"""
KITTI Odometry evaluation for vista-slam.
Run on KITTI Odometry dataset (sequences 00-10 have GT poses).

Examples:
  python evaluation_kitti.py --config configs/kitti.yaml \
      --dataset_folder /path/to/kitti/dataset \
      --output output/kitti_debug

  python evaluation_kitti.py --config configs/kitti.yaml \
      --dataset_folder /path/to/kitti/dataset \
      --output output/kitti_debug \
      --sequences 00 05
"""

if __name__ == "__main__":
    import argparse
    import os
    import yaml
    import munch
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="KITTI Odometry evaluation for vista-slam")
    parser.add_argument("--config", type=str, default="configs/kitti.yaml", help="Path to YAML config")
    parser.add_argument("--dataset_folder", type=str, required=True,
                        help="KITTI Odometry root (contains sequences/ and poses/)")
    parser.add_argument("--output", type=str, help="Output folder")
    parser.add_argument("--sequences", type=str, nargs="+", default=["00"],
                        help="Sequence IDs to evaluate (00-10 have GT)")
    parser.add_argument("--camera", type=str, default="image_2", choices=["image_2", "image_3"],
                        help="Left (image_2) or right (image_3) camera")
    parser.add_argument("--first_n", type=int, default=500,
                        help="Evaluate only first N frames for debugging")
    parser.add_argument("--invert_est_pose", action="store_true",
                        help="Invert estimated poses before evaluation")

    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    if args.output is not None:
        cfg["output_dir"] = args.output
    cfg["dataset_folder"] = os.path.abspath(args.dataset_folder)
    cfg = munch.Munch(cfg)

    import torch
    import numpy as np
    import torch.backends.cudnn as cudnn
    import tqdm
    from colorama import Fore

    from vista_slam.slam import OnlineSLAM
    from vista_slam.eval.eval_traj import full_traj_eval
    from vista_slam.eval.eval_kitti_metrics import kitti_odometry_metrics_from_aligned
    from vista_slam.datasets.slam_kitti import SLAM_KITTI
    from vista_slam.utils.slam_utils import FontColor, print_msg

    print = print_msg

    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    cudnn.benchmark = True

    dataset_name = "kitti"
    output_folder = cfg.output_dir
    os.makedirs(output_folder, exist_ok=True)

    sequences_dir = os.path.join(cfg.dataset_folder, "sequences")
    poses_dir = os.path.join(cfg.dataset_folder, "poses")
    if not os.path.isdir(sequences_dir):
        raise FileNotFoundError(f"Expected sequences folder: {sequences_dir}")

    traj_errors = []
    kitti_trans = []
    kitti_rot = []
    seq_done = []

    def poses_to_xyz(poses):
        poses = np.asarray(poses)
        if poses.ndim == 3 and poses.shape[1:] == (4, 4):
            return poses[:, :3, 3]
        raise ValueError(f"Expected poses of shape (N,4,4), got {poses.shape}")
    def maybe_invert_pose_list(poses, invert=False):
        if not invert:
            return poses
        return [np.linalg.inv(p) for p in poses]

    def save_traj_plane_plot(est_xyz, gt_xyz, plane, save_path, title=None):
        axis_map = {
            "xy": (0, 1),
            "xz": (0, 2),
            "yz": (1, 2),
        }
        if plane not in axis_map:
            raise ValueError(f"Unsupported plane: {plane}")

        a, b = axis_map[plane]
        labels = ["x", "y", "z"]

        plt.figure(figsize=(8, 6))
        plt.plot(gt_xyz[:, a], gt_xyz[:, b], "--", label="reference", color="gray")
        plt.plot(est_xyz[:, a], est_xyz[:, b], label="estimate")
        plt.xlabel(f"{labels[a]} (m)")
        plt.ylabel(f"{labels[b]} (m)")
        plt.title(title or f"Trajectory on {plane.upper()} plane")
        plt.axis("equal")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    def save_traj_3d_plot(est_xyz, gt_xyz, save_path, title=None):
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], gt_xyz[:, 2], "--", label="reference", color="gray")
        ax.plot(est_xyz[:, 0], est_xyz[:, 1], est_xyz[:, 2], label="estimate")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel("z (m)")
        ax.set_title(title or "3D trajectory")
        ax.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    def save_all_traj_plots(raw_est_poses, gt_poses, traj_est_aligned, traj_ref_aligned, out_dir, prefix="traj"):
        os.makedirs(out_dir, exist_ok=True)

        raw_est_xyz = poses_to_xyz(np.asarray(raw_est_poses))
        raw_gt_xyz = poses_to_xyz(np.asarray(gt_poses))

        aligned_est_xyz = traj_est_aligned.positions_xyz
        aligned_gt_xyz = traj_ref_aligned.positions_xyz

        for plane in ["xy", "xz", "yz"]:
            save_traj_plane_plot(
                raw_est_xyz,
                raw_gt_xyz,
                plane=plane,
                save_path=os.path.join(out_dir, f"{prefix}_raw_{plane}.png"),
                title=f"Raw trajectory on {plane.upper()} plane",
            )
            save_traj_plane_plot(
                aligned_est_xyz,
                aligned_gt_xyz,
                plane=plane,
                save_path=os.path.join(out_dir, f"{prefix}_aligned_{plane}.png"),
                title=f"Aligned trajectory on {plane.upper()} plane",
            )

        save_traj_3d_plot(
            raw_est_xyz,
            raw_gt_xyz,
            save_path=os.path.join(out_dir, f"{prefix}_raw_3d.png"),
            title="Raw 3D trajectory",
        )
        save_traj_3d_plot(
            aligned_est_xyz,
            aligned_gt_xyz,
            save_path=os.path.join(out_dir, f"{prefix}_aligned_3d.png"),
            title="Aligned 3D trajectory",
        )

    for seq in args.sequences:
        seq_path = os.path.join(sequences_dir, seq)
        if not os.path.isdir(seq_path):
            print(f"[Skip] sequence {seq} not found at {seq_path}", color=FontColor.WARNING)
            continue

        pose_file = os.path.join(poses_dir, f"{seq}.txt")
        if not os.path.isfile(pose_file):
            print(f"[Skip] no GT poses for {seq} (missing {pose_file})", color=FontColor.WARNING)
            continue

        dataset = SLAM_KITTI(
            seq_path,
            resolution=None,
            camera=args.camera,
            invert_pose_gt=False,
            keep_first_frame_identity=True,
            keep_aspect_resize_long_side=1216,
            use_crop_resize_helper=False,
        )

        slam = OnlineSLAM(
            ckpt_path=cfg.STA_pretrain_path,
            vocab_path=cfg.vocab_path,
            verbose=cfg.verbose,
            max_view_num=cfg.max_view_num,
            neighbor_edge_num=cfg.neighbor_edge_num,
            loop_edge_num=cfg.loop_edge_num,
            loop_dist_min=cfg.loop_dist_min,
            loop_nms=cfg.loop_nms,
            loop_cand_thresh_neighbor=cfg.loop_cand_thresh_neighbor,
            conf_thres=cfg.point_conf_thres,
            rel_pose_thres=cfg.rel_pose_thres,
            flow_thres=cfg.flow_thres,
            pgo_every=cfg.pgo_every,
        )

        last = min(len(dataset), args.first_n)
        inputs = list(range(0, last, 1))

        gt_poses = []
        gt_depth = []

        pbar = tqdm.tqdm(
            total=len(inputs),
            desc=Fore.GREEN + f"[KITTI {seq}]" + Fore.RESET,
            bar_format="{l_bar}{bar}| [{n_fmt}/{total_fmt}]",
            position=0,
        )

        for idx, t in enumerate(inputs):
            pbar.n = idx + 1
            pbar.refresh()

            data = dataset[t]
            img_gray = (data.gray.squeeze(0).numpy() * 255).astype(np.uint8)
            img_shape = torch.tensor(data.rgb.shape[1:3]).unsqueeze(0)
            img = data.rgb.unsqueeze(0).to(slam.device)

            input_value = {
                "rgb": img,
                "shape": img_shape,
                "gray": img_gray,
                "view_name": data.img_name,
            }

            gt_depth.append(data.depth)
            K = data.intrinsic
            gt_poses.append(data.camera_pose)

            slam.step(input_value, force_pgo=(idx == len(inputs) - 1))

        pbar.close()
        torch.cuda.empty_cache()

        # est_poses = []
        # for i in range(slam.view_num):
        #     view = slam.get_view(i, return_pose=True, return_depth=False, return_intri=False)
        #     est_poses.append(view.pose.cpu().numpy())
        est_poses_raw = []
        for i in range(slam.view_num):
            view = slam.get_view(i, return_pose=True, return_depth=False, return_intri=False)
            est_poses_raw.append(view.pose.cpu().numpy())

        est_poses = maybe_invert_pose_list(est_poses_raw, invert=args.invert_est_pose)

        out_prefix = f"{output_folder}/{dataset_name}_{seq}"
        slam.save_data_all(
            out_prefix,
            save_view_graph=True,
            traj_name_postfix=None,
            save_poses=True,
            save_images=True,
            save_depths=True,
            save_intrinsics=True,
            save_confs=True,
            save_ply=True,
            gt_poses=gt_poses,
            gt_depths=gt_depth,
            gt_intrinsics=K,
        )

        print("Evaluating trajectory (APE + KITTI metrics) ...", color=FontColor.EVAL)
        traj_est_aligned, traj_ref_aligned, r_a, t_a, s, ape_statistics = full_traj_eval(
            est_poses, gt_poses, out_prefix, "traj"
        )

        # save_all_traj_plots(
        #     raw_est_poses=est_poses,
        #     gt_poses=gt_poses,
        #     traj_est_aligned=traj_est_aligned,
        #     traj_ref_aligned=traj_ref_aligned,
        #     out_dir=out_prefix,
        #     prefix="traj",
        # )
        plot_prefix = "traj_inv_est" if args.invert_est_pose else "traj"
        save_all_traj_plots(
            raw_est_poses=est_poses,
            gt_poses=gt_poses,
            traj_est_aligned=traj_est_aligned,
            traj_ref_aligned=traj_ref_aligned,
            out_dir=out_prefix,
            prefix=plot_prefix,
        )

        print(f"Saved debug plots to {out_prefix}", color=FontColor.EVAL)
        print(f"Check especially: {out_prefix}/traj_raw_xz.png and {out_prefix}/traj_aligned_xz.png",
              color=FontColor.EVAL)

        traj_errors.append(ape_statistics["rmse"])
        seq_done.append(seq)

        kitti_stats = kitti_odometry_metrics_from_aligned(traj_est_aligned, traj_ref_aligned)
        kitti_trans.append(kitti_stats["trans_error_percent"])
        kitti_rot.append(kitti_stats["rot_error_deg_per_m"])

        output_str = "#" * 35 + f"\nEvaluation KITTI sequence {seq}\n"
        output_str += "#" * 10 + " (1) APE - same as original vista-slam/TUM " + "#" * 10 + "\n"
        output_str += f"  frames evaluated: {len(inputs)}\n"
        output_str += f"  invert_est_pose: {args.invert_est_pose}\n"
        output_str += f"  scale-aligned trajectory RMSE [m]: {ape_statistics['rmse']}\n"
        output_str += f"  relative scale: {s}\n"
        output_str += f"  relative rotation:\n{r_a}\n"
        output_str += f"  relative translation: {t_a}\n"
        output_str += f"  APE statistics: {ape_statistics}\n"
        output_str += "#" * 10 + " (2) KITTI official metrics " + "#" * 10 + "\n"
        output_str += f"  translation error [%]: {kitti_stats['trans_error_percent']:.4f}\n"
        output_str += f"  rotation error [deg/m]: {kitti_stats['rot_error_deg_per_m']:.6f}\n"
        output_str += f"  (segments 100-800m, total length {kitti_stats['total_length_m']:.1f}m)\n"
        output_str += "#" * 10 + " (3) saved debug plots " + "#" * 10 + "\n"
        output_str += f"  raw xy: {out_prefix}/traj_raw_xy.png\n"
        output_str += f"  raw xz: {out_prefix}/traj_raw_xz.png\n"
        output_str += f"  raw yz: {out_prefix}/traj_raw_yz.png\n"
        output_str += f"  aligned xy: {out_prefix}/traj_aligned_xy.png\n"
        output_str += f"  aligned xz: {out_prefix}/traj_aligned_xz.png\n"
        output_str += f"  aligned yz: {out_prefix}/traj_aligned_yz.png\n"
        output_str += f"  raw 3d: {out_prefix}/traj_raw_3d.png\n"
        output_str += f"  aligned 3d: {out_prefix}/traj_aligned_3d.png\n"
        output_str += "#" * 35 + "\n"

        with open(f"{out_prefix}/evaluation_results.txt", "w") as fp:
            fp.write(output_str)

        print(output_str, color=FontColor.EVAL)

    for i, seq in enumerate(seq_done):
        print(
            f"{seq}: APE RMSE = {traj_errors[i]:.6f} m  |  "
            f"KITTI trans = {kitti_trans[i]:.4f} %  |  "
            f"KITTI rot = {kitti_rot[i]:.6f} deg/m",
            color=FontColor.EVAL
        )

    if traj_errors:
        avg_rmse = sum(traj_errors) / len(traj_errors)
        avg_trans = sum(kitti_trans) / len(kitti_trans)
        avg_rot = sum(kitti_rot) / len(kitti_rot)

        print("Average:", color=FontColor.EVAL)
        print(f"  APE RMSE (m): {avg_rmse}", color=FontColor.EVAL)
        print(f"  KITTI trans (%): {avg_trans}  |  KITTI rot (deg/m): {avg_rot}", color=FontColor.EVAL)

        with open(os.path.join(output_folder, "avg_traj_rmse.txt"), "w") as f:
            f.write(f"APE_RMSE_m: {avg_rmse}\n")
            f.write(f"KITTI_trans_percent: {avg_trans}\n")
            f.write(f"KITTI_rot_deg_per_m: {avg_rot}\n")
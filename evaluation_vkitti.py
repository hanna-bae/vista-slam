"""
Virtual KITTI 2 evaluation for vista-slam.
Run on Virtual KITTI 2 (Scene01, 02, 06, 18, 20 and variants).
Usage:
  python evaluation_vkitti.py --config configs/vkitti.yaml --dataset_folder /path/to/vkitti2 --output output/vkitti
  python evaluation_vkitti.py --config configs/vkitti.yaml --dataset_folder /path/to/vkitti2 --scenes Scene01 Scene02 --variants clone
"""
if __name__ == "__main__":
    import argparse
    import os
    import yaml
    import munch

    parser = argparse.ArgumentParser(description="Virtual KITTI 2 evaluation for vista-slam")
    parser.add_argument("--config", type=str, default="configs/vkitti.yaml", help="Path to YAML config")
    parser.add_argument("--dataset_folder", type=str, required=True,
                        help="Virtual KITTI 2 root (contains Scene01, Scene02, ...)")
    parser.add_argument("--output", type=str, help="Output folder")
    parser.add_argument("--scenes", type=str, nargs="+",
                        default=["Scene01", "Scene02", "Scene06", "Scene18", "Scene20"],
                        help="Scene names to evaluate")
    parser.add_argument("--variants", type=str, nargs="+", default=["clone"],
                        help="Variants per scene (e.g. clone, fog, morning)")
    parser.add_argument("--no_depth", action="store_true", help="Do not load depth (use dummy)")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    if args.output is not None:
        cfg["output_dir"] = args.output
    cfg["dataset_folder"] = os.path.abspath(args.dataset_folder)
    cfg = munch.Munch(cfg)

    import torch
    import numpy as np
    from vista_slam.slam import OnlineSLAM
    from vista_slam.eval.eval_traj import full_traj_eval
    from vista_slam.datasets.slam_vkitti import SLAM_VKITTI
    from vista_slam.bev_pretrained import build_midas_depth_predictor, build_dino_feature_extractor
    import torch.backends.cudnn as cudnn
    from vista_slam.utils.slam_utils import FontColor, print_msg
    import tqdm
    from colorama import Fore

    print = print_msg

    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    cudnn.benchmark = True

    dataset_name = "vkitti"
    output_folder = cfg.output_dir
    os.makedirs(output_folder, exist_ok=True)

    use_depth = not args.no_depth
    traj_errors = []
    run_names = []

    for scene in args.scenes:
        for variant in args.variants:
            path_to_variant = os.path.join(cfg.dataset_folder, scene, variant)
            if not os.path.isdir(path_to_variant):
                print(f"[Skip] {scene}/{variant} not found at {path_to_variant}", color=FontColor.WARNING)
                continue
            run_name = f"{scene}_{variant}"
            try:
                dataset = SLAM_VKITTI(path_to_variant, resolution=(224, 224), use_depth=use_depth)
            except FileNotFoundError as e:
                print(f"[Skip] {run_name}: {e}", color=FontColor.WARNING)
                continue

            stride = cfg.stride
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
                use_bev_edge=getattr(cfg, "use_bev_edge", True),
                bev_min_baseline=getattr(cfg, "bev_min_baseline", 10),
                bev_quality_thresh=getattr(cfg, "bev_quality_thresh", 0.45),
                bev_resolution=getattr(cfg, "bev_resolution", 0.1),
                bev_edge_weight=getattr(cfg, "bev_edge_weight", 0.3),
                log_bev_debug=getattr(cfg, "log_bev_debug", False),
                bev_as_verifier_only=getattr(cfg, "bev_as_verifier_only", False),
            )
            if getattr(cfg, "use_bev_edge", False) and getattr(cfg, "use_bev_pretrained_backbones", True):
                try:
                    bev_device = torch.device(getattr(cfg, "bev_backbone_device", str(slam.device)))
                    depth_predictor = build_midas_depth_predictor(bev_device)
                    dino_feature_extractor = build_dino_feature_extractor(bev_device)
                    slam.register_bev_backbones(
                        depth_predictor=depth_predictor,
                        dino_feature_extractor=dino_feature_extractor,
                    )
                    print("[BEV] pretrained backbones attached", color=FontColor.INFO)
                except Exception as e:
                    print(f"[BEV][WARN] failed to attach pretrained backbones: {e}", color=FontColor.WARNING)

            last = len(dataset)
            inputs = list(range(1, last, stride))
            if len(inputs) > cfg.max_view_num:
                inputs = list(torch.linspace(0, last - 1, steps=cfg.max_view_num).long().tolist())

            gt_poses = []
            gt_depth = []
            first = True
            pbar = tqdm.tqdm(
                total=len(inputs),
                desc=Fore.GREEN + f"[VKITTI {run_name}]" + Fore.RESET,
                bar_format="{l_bar}{bar}| [{n_fmt}/{total_fmt}]",
                position=0,
            )
            for idx in range(len(inputs)):
                t = inputs[idx]
                pbar.n = idx + 1
                pbar.refresh()
                data = dataset[t]
                img_gray = (data.gray.squeeze(0).numpy() * 255).astype(np.uint8)
                img_shape = torch.tensor(data.rgb.shape[1:3]).unsqueeze(0)
                img = data.rgb.unsqueeze(0).to(slam.device)
                input_value = {"rgb": img, "shape": img_shape, "gray": img_gray, "view_name": data.img_name}
                gt_depth.append(data.depth)
                K = data.intrinsic
                gt_poses.append(data.camera_pose)
                slam.step(input_value, force_pgo=(idx == len(inputs) - 1))
                if first:
                    first = False
            pbar.close()
            torch.cuda.empty_cache()

            est_poses = []
            for i in range(slam.view_num):
                view = slam.get_view(i, return_pose=True, return_depth=False, return_intri=False)
                est_poses.append(view.pose.cpu().numpy())

            out_prefix = f"{output_folder}/{dataset_name}_{run_name}"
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

            print("Evaluating trajectory ...", color=FontColor.EVAL)
            _, _, r_a, t_a, s, ape_statistics = full_traj_eval(
                est_poses, gt_poses, out_prefix, "traj"
            )
            traj_errors.append(ape_statistics["rmse"])
            run_names.append(run_name)

            output_str = "#" * 35 + f"\nEvaluation VKITTI {run_name}\n"
            output_str += "#" * 10 + "traj evaluation" + "#" * 10 + "\n"
            output_str += f"relative scale: {s}\n"
            output_str += f"relative rotation:\n{r_a}\n"
            output_str += f"relative translation: {t_a}\n"
            output_str += f"statistics:\n{ape_statistics}\n"
            output_str += "#" * 35 + "\n"
            with open(f"{out_prefix}/evaluation_results.txt", "w") as fp:
                fp.write(output_str)
            print(output_str, color=FontColor.EVAL)

    for i, name in enumerate(run_names):
        print(f"{name}: traj RMSE = {traj_errors[i]:.6f}", color=FontColor.EVAL)
    if traj_errors:
        avg_rmse = sum(traj_errors) / len(traj_errors)
        print("avg traj RMSE:", avg_rmse, color=FontColor.EVAL)
        with open(os.path.join(output_folder, "avg_traj_rmse.txt"), "w") as f:
            f.write(f"{avg_rmse}\n")

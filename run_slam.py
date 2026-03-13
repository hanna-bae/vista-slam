import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from vista_slam.datasets.slam_tumrgbd import SLAM_TUMRGBD
from vista_slam.eval.eval_traj import full_traj_eval


def resolve_tum_scene_dir(dataset_root: Path, sequence: str) -> Path:
    if sequence.startswith("rgbd_dataset_freiburg"):
        scene_dir = dataset_root / sequence
        if scene_dir.exists():
            return scene_dir
        raise FileNotFoundError(f"Scene not found: {scene_dir}")

    candidates = sorted(dataset_root.glob(f"rgbd_dataset_freiburg*_{sequence}"))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous sequence '{sequence}'. Candidates: {[c.name for c in candidates]}")
    raise FileNotFoundError(f"Cannot resolve sequence '{sequence}' under {dataset_root}")


def evaluate_ate_for_run(scene_dir: Path, output_dir: Path) -> float:
    est_path = output_dir / "trajectory.npy"
    vg_path = output_dir / "view_graph.npz"
    if not est_path.exists():
        raise FileNotFoundError(f"Missing trajectory file: {est_path}")
    if not vg_path.exists():
        raise FileNotFoundError(f"Missing view graph file: {vg_path}")
    est_poses = np.load(est_path).astype(np.float32)
    vg = np.load(vg_path, allow_pickle=True)
    view_names = [str(v) for v in vg["view_names"].tolist()]

    dataset = SLAM_TUMRGBD(str(scene_dir), resolution=(224, 224))

    gt_pose_by_name = {}
    for idx in range(len(dataset)):
        data = dataset[idx]
        gt_pose_by_name[Path(data.img_name).name] = data.camera_pose

    gt_poses = []
    for vn in view_names:
        key = Path(vn).name
        if key not in gt_pose_by_name:
            raise KeyError(f"Cannot find GT pose for keyframe image: {key}")
        gt_poses.append(gt_pose_by_name[key])

    if len(gt_poses) != len(est_poses):
        raise RuntimeError(
            f"Pose count mismatch for {scene_dir.name}: est={len(est_poses)} gt={len(gt_poses)}"
        )

    _, _, _, _, _, ape_statistics = full_traj_eval(
        list(est_poses),
        gt_poses,
        str(output_dir),
        "traj_eval",
    )
    return float(ape_statistics["rmse"])


def save_typed_edge_plot(output_dir: Path):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] skip edge visualization (matplotlib unavailable): {e}")
        return
    traj_path = output_dir / "trajectory.npy"
    edge_path = output_dir / "typed_edges.npz"
    if (not traj_path.exists()) or (not edge_path.exists()):
        return
    traj = np.load(traj_path).astype(np.float32)
    edges = np.load(edge_path, allow_pickle=True)
    src_views = edges["src_views"].astype(np.int32)
    dst_views = edges["dst_views"].astype(np.int32)
    edge_types = edges["edge_types"]

    xy = traj[:, :2, 3]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(xy[:, 0], xy[:, 1], color="royalblue", linewidth=1.5, label="trajectory")

    for s, d, t in zip(src_views, dst_views, edge_types):
        if s < 0 or d < 0 or s >= len(xy) or d >= len(xy):
            continue
        if s == d:
            continue
        color = "red" if str(t) == "bev" else "gray"
        alpha = 0.75 if str(t) == "bev" else 0.25
        lw = 1.0 if str(t) == "bev" else 0.5
        ax.plot([xy[s, 0], xy[d, 0]], [xy[s, 1], xy[d, 1]], color=color, alpha=alpha, linewidth=lw)

    ax.set_title("Pose Graph Edges (odometry=gray, BEV=red)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "pose_graph_edges.png", dpi=180)
    plt.close(fig)


def run_single_scene(repo_root: Path, dataset_root: Path, scene_dir: Path, args):
    cfg_path = repo_root / "configs" / "tumrgbd.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["device"] = args.device
    cfg["use_bev_edge"] = bool(args.enable_bev_pose and (not args.disable_bev_pose))
    if args.log_bev_debug:
        cfg["log_bev_debug"] = True
    if args.max_view_num is not None:
        cfg["max_view_num"] = int(args.max_view_num)
    if args.pgo_every is not None:
        cfg["pgo_every"] = int(args.pgo_every)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg["output_dir"] = str(output_dir)
    image_glob = scene_dir / "rgb" / "*.png"

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fp:
        yaml.safe_dump(cfg, fp)
        tmp_cfg = fp.name
    try:
        cmd = [
            "python",
            str(repo_root / "run.py"),
            "--config",
            tmp_cfg,
            "--images",
            str(image_glob),
            "--output",
            str(output_dir),
        ]
        subprocess.run(cmd, check=True)
    finally:
        if os.path.exists(tmp_cfg):
            os.remove(tmp_cfg)

    ate_rmse = evaluate_ate_for_run(scene_dir=scene_dir, output_dir=output_dir)
    save_typed_edge_plot(output_dir)
    return ate_rmse


def run_all_tum_scenes(repo_root: Path, dataset_root: Path, args):
    scenes = sorted(dataset_root.glob("rgbd_dataset_freiburg*"))
    scenes = [s for s in scenes if s.is_dir() and (s / "rgb").exists()]
    if len(scenes) == 0:
        raise RuntimeError(f"No TUM scenes found under {dataset_root}")

    logs_root = Path(args.logs_root)
    outputs_root = Path(args.outputs_root)
    logs_root.mkdir(parents=True, exist_ok=True)
    outputs_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for scene_dir in scenes:
        scene_name = scene_dir.name
        scene_log_dir = logs_root / scene_name
        scene_out_dir = outputs_root / scene_name
        scene_log_dir.mkdir(parents=True, exist_ok=True)
        scene_out_dir.mkdir(parents=True, exist_ok=True)

        baseline_output = scene_out_dir / "baseline"
        bev_output = scene_out_dir / "bev"
        baseline_output.mkdir(parents=True, exist_ok=True)
        bev_output.mkdir(parents=True, exist_ok=True)

        baseline_args = argparse.Namespace(**vars(args))
        baseline_args.output = str(baseline_output)
        baseline_args.enable_bev_pose = False
        baseline_args.disable_bev_pose = True
        ate_baseline = run_single_scene(repo_root, dataset_root, scene_dir, baseline_args)
        (scene_log_dir / "baseline_ate.txt").write_text(f"{ate_baseline:.6f}\n")

        bev_args = argparse.Namespace(**vars(args))
        bev_args.output = str(bev_output)
        bev_args.enable_bev_pose = True
        bev_args.disable_bev_pose = False
        ate_bev = run_single_scene(repo_root, dataset_root, scene_dir, bev_args)
        (scene_log_dir / "bev_edge_ate.txt").write_text(f"{ate_bev:.6f}\n")

        improvement = ate_baseline - ate_bev
        result_txt = (
            "===== RESULT =====\n"
            f"ATE baseline: {ate_baseline:.6f}\n"
            f"ATE BEV: {ate_bev:.6f}\n"
            f"improvement: {improvement:.6f}\n"
        )
        (scene_log_dir / "result.txt").write_text(result_txt)
        print(result_txt)

        summary_rows.append((scene_name, ate_baseline, ate_bev, improvement))

    summary_path = logs_root / "all_scenes_summary.txt"
    lines = ["scene,ate_baseline,ate_bev,improvement"]
    for row in summary_rows:
        lines.append(f"{row[0]},{row[1]:.6f},{row[2]:.6f},{row[3]:.6f}")
    summary_path.write_text("\n".join(lines) + "\n")
    print(f"[INFO] saved scene summary: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="TUM BEV-SLAM runner")
    parser.add_argument("--dataset", type=str, default="tum")
    parser.add_argument("--sequence", type=str, default="fr1_360")
    parser.add_argument("--enable_bev_pose", action="store_true")
    parser.add_argument("--bev_edge", action="store_true")
    parser.add_argument("--disable_bev_pose", action="store_true")
    parser.add_argument("--log_bev_debug", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dataset_root", type=str, default="/mnt/nfs_shared_data/dataset/tum")
    parser.add_argument("--output", type=str, default="output/bev_slam_test")
    parser.add_argument("--max_view_num", type=int, default=None)
    parser.add_argument("--pgo_every", type=int, default=None)
    parser.add_argument("--run_all_tum_scenes", action="store_true")
    parser.add_argument("--logs_root", type=str, default="logs/tum_all")
    parser.add_argument("--outputs_root", type=str, default="output/tum_all")
    args = parser.parse_args()

    if args.dataset.lower() != "tum":
        raise ValueError("현재 run_slam.py는 tum 데이터셋만 지원합니다.")
    if args.enable_bev_pose and args.disable_bev_pose:
        raise ValueError("--enable_bev_pose and --disable_bev_pose cannot be both set.")
    if args.bev_edge:
        # 기존 스크립트 호환용 플래그: --enable_bev_pose와 동일 의미로 취급
        args.enable_bev_pose = True

    repo_root = Path(__file__).resolve().parent
    dataset_root = Path(args.dataset_root)

    if args.run_all_tum_scenes:
        run_all_tum_scenes(repo_root, dataset_root, args)
        return

    scene_dir = resolve_tum_scene_dir(dataset_root, args.sequence)
    ate_rmse = run_single_scene(repo_root, dataset_root, scene_dir, args)
    log_dir = Path("logs") / scene_dir.name
    log_dir.mkdir(parents=True, exist_ok=True)
    ate_file = log_dir / ("bev_edge_ate.txt" if args.enable_bev_pose and (not args.disable_bev_pose) else "baseline_ate.txt")
    ate_file.write_text(f"{ate_rmse:.6f}\n")
    print(f"[INFO] ATE RMSE saved: {ate_file}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Check that KITTI or Virtual KITTI 2 dataset folder has the expected layout.
Usage:
  python scripts/check_dataset_layout.py kitti /path/to/kitti/odometry/dataset
  python scripts/check_dataset_layout.py vkitti /path/to/vkitti2
"""
import argparse
import os
import sys


def check_kitti(root: str) -> bool:
    root = os.path.abspath(root)
    sequences_dir = os.path.join(root, "sequences")
    poses_dir = os.path.join(root, "poses")
    ok = True
    if not os.path.isdir(sequences_dir):
        print(f"[FAIL] Missing: {sequences_dir}")
        ok = False
    if not os.path.isdir(poses_dir):
        print(f"[WARN] Missing: {poses_dir} (GT poses; required for eval)")
        ok = False
    if not ok:
        return False
    seqs = [d for d in os.listdir(sequences_dir) if os.path.isdir(os.path.join(sequences_dir, d))]
    seqs.sort()
    if not seqs:
        print("[FAIL] No sequence folders under sequences/")
        return False
    print(f"[OK] Found sequences: {seqs}")
    for seq in seqs:
        seq_path = os.path.join(sequences_dir, seq)
        calib = os.path.join(seq_path, "calib.txt")
        img2 = os.path.join(seq_path, "image_2")
        if not os.path.isfile(calib):
            print(f"  [WARN] {seq}: missing calib.txt")
        else:
            print(f"  [OK] {seq}: calib.txt")
        if not os.path.isdir(img2):
            print(f"  [WARN] {seq}: missing image_2/")
        else:
            n = len([f for f in os.listdir(img2) if f.endswith((".png", ".jpg"))])
            print(f"  [OK] {seq}: image_2/ ({n} images)")
        pose_file = os.path.join(poses_dir, f"{seq}.txt")
        if os.path.isfile(pose_file):
            with open(pose_file) as f:
                n_poses = sum(1 for _ in f if _.strip())
            print(f"  [OK] {seq}: poses ({n_poses} poses)")
        else:
            print(f"  [WARN] {seq}: no poses/{seq}.txt (no GT for eval)")
    return True


def check_vkitti(root: str) -> bool:
    root = os.path.abspath(root)
    ok = True
    scenes = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and d.startswith("Scene")]
    scenes.sort()
    if not scenes:
        print(f"[FAIL] No SceneXX folders under {root}")
        return False
    print(f"[OK] Found scenes: {scenes}")
    for scene in scenes:
        scene_path = os.path.join(root, scene)
        pose_file = os.path.join(scene_path, "pose.txt")
        if not os.path.isfile(pose_file):
            pose_file = os.path.join(scene_path, "poses.txt")
        if not os.path.isfile(pose_file):
            print(f"  [WARN] {scene}: no pose.txt / poses.txt")
        else:
            print(f"  [OK] {scene}: {os.path.basename(pose_file)}")
        intrinsic = os.path.join(scene_path, "intrinsic.txt")
        if not os.path.isfile(intrinsic):
            intrinsic = os.path.join(scene_path, "calib.txt")
        if not os.path.isfile(intrinsic):
            print(f"  [WARN] {scene}: no intrinsic.txt / calib.txt")
        else:
            print(f"  [OK] {scene}: {os.path.basename(intrinsic)}")
        variants = [d for d in os.listdir(scene_path) if os.path.isdir(os.path.join(scene_path, d))
                    and not d.startswith(".") and d not in ("frames", "bboxes", "info", "colors")]
        for var in variants[:5]:  # show first 5
            rgb_dir = os.path.join(scene_path, var, "frames", "rgb", "Camera_0")
            if os.path.isdir(rgb_dir):
                n = len([f for f in os.listdir(rgb_dir) if f.endswith((".jpg", ".png"))])
                print(f"    [OK] {scene}/{var}: rgb Camera_0 ({n} images)")
            else:
                print(f"    [WARN] {scene}/{var}: no frames/rgb/Camera_0/")
        if len(variants) > 5:
            print(f"    ... and {len(variants) - 5} more variants")
    return True


def main():
    parser = argparse.ArgumentParser(description="Check KITTI / VKITTI dataset layout")
    parser.add_argument("dataset", choices=["kitti", "vkitti"], help="Dataset type")
    parser.add_argument("path", help="Path to dataset root")
    args = parser.parse_args()
    if args.dataset == "kitti":
        ok = check_kitti(args.path)
    else:
        ok = check_vkitti(args.path)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

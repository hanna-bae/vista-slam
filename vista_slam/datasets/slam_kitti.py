# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
"""
KITTI Odometry dataset loader for vista-slam evaluation.
Supports standard KITTI Odometry layout: dataset_root/sequences/XX/image_2, dataset_root/poses/XX.txt
"""
import numpy as np
import os.path as osp
import os
import glob
import cv2
import munch
import torchvision.transforms as tvf

from .base.base_view_graph_dataset import BaseViewGraphDataset
from ..utils.image import imread_cv2


def read_calib_kitti(calib_path):
    """Read KITTI calib.txt and return 3x3 intrinsic for image_2 (P2)."""
    with open(calib_path, "r") as f:
        lines = f.readlines()
    P2 = None
    for line in lines:
        if line.startswith("P2:"):
            P2 = np.array([float(x) for x in line.strip().split()[1:13]], dtype=np.float32).reshape(3, 4)
            break
    if P2 is None:
        raise FileNotFoundError(f"P2 not found in {calib_path}")
    return P2[:3, :3].copy()


def read_poses_kitti(poses_path):
    """
    Read KITTI poses.txt (one 3x4 matrix per line, world-to-camera).
    Returns list of 4x4 camera-to-world (c2w), first frame identity.
    """
    with open(poses_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    c2w_list = []
    for line in lines:
        vals = np.array([float(x) for x in line.split()], dtype=np.float64).reshape(3, 4)
        # KITTI: each line is world-to-camera [R|t]. We want c2w = inv(w2c).
        R, t = vals[:, :3], vals[:, 3]
        w2c = np.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        c2w = np.linalg.inv(w2c)
        c2w_list.append(c2w.astype(np.float32))
    if not c2w_list:
        return c2w_list
    # First frame as identity (relative trajectory like TUM)
    first_inv = np.linalg.inv(c2w_list[0])
    return [first_inv @ c2w for c2w in c2w_list]


class SLAM_KITTI(BaseViewGraphDataset):
    """
    KITTI Odometry dataset for SLAM evaluation.
    Expects:
      - dataset_root/sequences/<seq>/image_2/*.png  (or image_3 for right camera)
      - dataset_root/sequences/<seq>/calib.txt
      - dataset_root/poses/<seq>.txt  (only for sequences 00-10; 11-21 are test without GT)
    No depth in standard odometry; dummy depth is returned for API compatibility.
    """

    def __init__(self, path_to_sequence, resolution=(224, 224), camera="image_2"):
        super().__init__(resolution=resolution)
        self.resolution = resolution
        self.camera = camera
        self.input_folder = path_to_sequence.rstrip("/")
        self.color_paths = self._load_image_list()
        self.n_img = len(self.color_paths)
        self.intri = read_calib_kitti(osp.join(self.input_folder, "calib.txt"))
        self.poses = []
        pose_file = self._poses_path()
        if osp.isfile(pose_file):
            self.poses = read_poses_kitti(pose_file)
            if len(self.poses) != self.n_img:
                # Subsample or truncate to match image count
                if len(self.poses) < self.n_img:
                    self.color_paths = self.color_paths[: len(self.poses)]
                    self.n_img = len(self.poses)
                else:
                    self.poses = self.poses[: self.n_img]
        else:
            self.poses = [np.eye(4, dtype=np.float32)] * self.n_img  # no GT

    def _poses_path(self):
        # path_to_sequence = dataset_root/sequences/00 -> poses at dataset_root/poses/00.txt
        base = osp.dirname(self.input_folder)
        seq = osp.basename(self.input_folder)
        return osp.normpath(osp.join(base, "..", "poses", f"{seq}.txt"))

    def _load_image_list(self):
        img_dir = osp.join(self.input_folder, self.camera)
        paths = sorted(glob.glob(osp.join(img_dir, "*.png")))
        if not paths:
            paths = sorted(glob.glob(osp.join(img_dir, "*.jpg")))
        if not paths:
            raise FileNotFoundError(f"No images under {img_dir}")
        return paths

    def __getitem__(self, i):
        value = munch.Munch()
        camera_pose = self.poses[i].astype(np.float32)
        rgb_image = imread_cv2(self.color_paths[i])
        # No depth in KITTI odometry; use dummy for API compatibility
        h, w = rgb_image.shape[:2]
        depthmap = np.zeros((h, w), dtype=np.float32)
        rgb_image, depthmap, intrinsic = self._crop_resize_if_necessary(
            rgb_image, depthmap, self.intri.copy(), self.resolution,
            w_edge=10, h_edge=10
        )
        ImgNorm = tvf.Compose([tvf.ToTensor(), tvf.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        ImgGray = tvf.Compose([tvf.ToTensor(), tvf.Grayscale(num_output_channels=1)])
        value["gray"] = ImgGray(rgb_image)
        value["rgb"] = ImgNorm(rgb_image)
        value["depth"] = depthmap
        value["intrinsic"] = intrinsic
        value["camera_pose"] = camera_pose
        value["pts3d_cam"] = np.zeros((*depthmap.shape, 3), dtype=np.float32)
        value["img_name"] = osp.basename(self.color_paths[i])
        return value

    def __len__(self):
        return self.n_img

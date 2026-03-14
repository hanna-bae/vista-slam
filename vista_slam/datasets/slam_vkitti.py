# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
"""
Virtual KITTI 2 dataset loader for vista-slam evaluation.
Structure: dataset_root/SceneXX/<variant>/frames/rgb/Camera_0/rgb_%05d.jpg,
           dataset_root/SceneXX/<variant>/frames/depth/Camera_0/depth_%05d.png,
           dataset_root/SceneXX/pose.txt (or poses.txt), intrinsic.txt
"""
import numpy as np
import os.path as osp
import os
import glob
import re
import cv2
import munch
import torchvision.transforms as tvf

from .base.base_view_graph_dataset import BaseViewGraphDataset
from ..utils.image import imread_cv2
from ..utils.geometry import depthmap_to_camera_coordinates


def read_intrinsic_vkitti(path):
    """Read VKITTI2 intrinsic.txt (3x3 or 3x4 matrix)."""
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    rows = []
    for line in lines:
        rows.append([float(x) for x in line.split()])
    K = np.array(rows, dtype=np.float32)
    if K.shape[1] == 4:
        K = K[:3, :3]
    return K


def read_poses_vkitti(path):
    """
    Read VKITTI2 pose.txt: one 4x4 matrix per frame (world-to-camera or camera-to-world).
    Common format: 12 values per line (3x4 row-major), then next 4 lines = 4x4.
    Or one 4x4 per frame in row-major (16 values per line).
    Returns list of 4x4 camera-to-world, first frame identity.
    """
    with open(path, "r") as f:
        content = f.read()
    # Try 12 values per line (3x4) like KITTI
    lines = [l.strip() for l in content.strip().split("\n") if l.strip()]
    poses = []
    i = 0
    while i < len(lines):
        line = lines[i]
        vals = [float(x) for x in line.split()]
        if len(vals) == 12:
            R = np.array(vals[:9], dtype=np.float64).reshape(3, 3)
            t = np.array(vals[9:12], dtype=np.float64)
            w2c = np.eye(4)
            w2c[:3, :3] = R
            w2c[:3, 3] = t
            c2w = np.linalg.inv(w2c)
            poses.append(c2w.astype(np.float32))
            i += 1
        elif len(vals) == 16:
            w2c = np.array(vals, dtype=np.float64).reshape(4, 4)
            c2w = np.linalg.inv(w2c)
            poses.append(c2w.astype(np.float32))
            i += 1
        else:
            # Multi-line 4x4
            mat = []
            for _ in range(4):
                if i >= len(lines):
                    break
                mat.append([float(x) for x in lines[i].split()])
                i += 1
            if len(mat) == 4:
                w2c = np.array(mat, dtype=np.float64)
                c2w = np.linalg.inv(w2c)
                poses.append(c2w.astype(np.float32))
            else:
                i += 1
    if not poses:
        return poses
    first_inv = np.linalg.inv(poses[0])
    return [first_inv @ p for p in poses]


class SLAM_VKITTI(BaseViewGraphDataset):
    """
    Virtual KITTI 2 dataset for SLAM evaluation.
    path_to_variant: path to a variant folder, e.g. dataset_root/Scene01/clone
    Expects:
      - path_to_variant/frames/rgb/Camera_0/rgb_*.jpg
      - path_to_variant/frames/depth/Camera_0/depth_*.png  (optional; dummy if missing)
      - path_to_variant/../pose.txt or ../poses.txt
      - path_to_variant/../intrinsic.txt
    """

    def __init__(self, path_to_variant, resolution=(224, 224), use_depth=True):
        super().__init__(resolution=resolution)
        self.resolution = resolution
        self.use_depth = use_depth
        self.input_folder = path_to_variant.rstrip("/")
        self.scene_folder = osp.dirname(self.input_folder)  # SceneXX
        self.color_paths = self._load_image_list()
        self.n_img = len(self.color_paths)
        self._depth_by_id = self._index_depth_by_frame_id() if use_depth else {}
        self.intri = self._load_intrinsic()
        self.poses = self._load_poses()
        if len(self.poses) != self.n_img:
            if len(self.poses) < self.n_img:
                self.color_paths = self.color_paths[: len(self.poses)]
                self.n_img = len(self.poses)
            else:
                self.poses = self.poses[: self.n_img]

    def _load_image_list(self):
        rgb_dir = osp.join(self.input_folder, "frames", "rgb", "Camera_0")
        paths = sorted(glob.glob(osp.join(rgb_dir, "rgb_*.jpg")))
        if not paths:
            paths = sorted(glob.glob(osp.join(rgb_dir, "*.png")))
        if not paths:
            raise FileNotFoundError(f"No RGB images under {rgb_dir}")
        return paths

    def _index_depth_by_frame_id(self):
        """Return dict frame_id -> depth path for alignment with RGB."""
        depth_dir = osp.join(self.input_folder, "frames", "depth", "Camera_0")
        if not osp.isdir(depth_dir):
            return {}
        paths = sorted(glob.glob(osp.join(depth_dir, "depth_*.png")))
        if not paths:
            paths = sorted(glob.glob(osp.join(depth_dir, "*.png")))
        return {self._frame_id_from_path(p): p for p in paths}

    def _frame_id_from_path(self, path):
        base = osp.basename(path)
        m = re.search(r"(\d+)", base)
        return int(m.group(1)) if m else -1

    def _load_intrinsic(self):
        for name in ("intrinsic.txt", "calib.txt"):
            p = osp.join(self.scene_folder, name)
            if osp.isfile(p):
                return read_intrinsic_vkitti(p)
        # Default VKITTI2 mono camera
        return np.array([
            [725.0087, 0, 620.5],
            [0, 725.0087, 187.0],
            [0, 0, 1.0]
        ], dtype=np.float32)

    def _load_poses(self):
        for name in ("pose.txt", "poses.txt"):
            p = osp.join(self.scene_folder, name)
            if osp.isfile(p):
                return read_poses_vkitti(p)
        return [np.eye(4, dtype=np.float32)] * self.n_img

    def __getitem__(self, i):
        value = munch.Munch()
        camera_pose = self.poses[i].astype(np.float32)
        rgb_image = imread_cv2(self.color_paths[i])
        h, w = rgb_image.shape[:2]
        frame_id = self._frame_id_from_path(self.color_paths[i])
        depth_path = self._depth_by_id.get(frame_id)
        if depth_path is not None:
            depthmap = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
            if depthmap is None:
                depthmap = np.zeros((h, w), dtype=np.float32)
            else:
                depthmap = np.asarray(depthmap, dtype=np.float32)
                if depthmap.max() > 1000:
                    depthmap = depthmap / 1000.0  # mm -> m
        else:
            depthmap = np.zeros((h, w), dtype=np.float32)
        rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))
        rgb_image, depthmap, intrinsic = self._crop_resize_if_necessary(
            rgb_image, depthmap, self.intri.copy(), self.resolution,
            w_edge=10, h_edge=10
        )
        pts3d_cam, _ = depthmap_to_camera_coordinates(depthmap, intrinsic)
        ImgNorm = tvf.Compose([tvf.ToTensor(), tvf.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        ImgGray = tvf.Compose([tvf.ToTensor(), tvf.Grayscale(num_output_channels=1)])
        value["gray"] = ImgGray(rgb_image)
        value["rgb"] = ImgNorm(rgb_image)
        value["depth"] = depthmap
        value["intrinsic"] = intrinsic
        value["camera_pose"] = camera_pose
        value["pts3d_cam"] = pts3d_cam
        value["img_name"] = osp.basename(self.color_paths[i])
        return value

    def __len__(self):
        return self.n_img

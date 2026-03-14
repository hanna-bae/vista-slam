# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).

"""
KITTI Odometry dataset loader for vista-slam evaluation.

Expected layout:
  dataset_root/
    sequences/
      00/
        image_2/
        image_3/
        calib.txt
    poses/
      00.txt

Notes:
- KITTI pose convention is easy to get wrong in custom pipelines.
- This loader supports both:
    1) using pose lines directly
    2) interpreting pose lines as w2c and inverting them
  so you can debug convention mismatch quickly.
- For KITTI, square resize like (224, 224) is strongly discouraged.
"""

import os
import os.path as osp
import glob
import cv2
import numpy as np
import munch
import torchvision.transforms as tvf

from .base.base_view_graph_dataset import BaseViewGraphDataset
from ..utils.image import imread_cv2


def read_calib_kitti(calib_path):
    """
    Read KITTI calib.txt and return 3x3 intrinsic for image_2 (P2) or image_3 (P3).

    By default this helper extracts P2 if present.
    You can extend this if right-camera intrinsics need to be selected explicitly.
    """
    with open(calib_path, "r") as f:
        lines = f.readlines()

    P2 = None
    for line in lines:
        if line.startswith("P2:"):
            P2 = np.array(
                [float(x) for x in line.strip().split()[1:13]],
                dtype=np.float32
            ).reshape(3, 4)
            break

    if P2 is None:
        raise FileNotFoundError(f"P2 not found in {calib_path}")

    return P2[:3, :3].copy()


def read_poses_kitti(
    poses_path,
    invert_pose=False,
    make_first_frame_identity=True,
):
    """
    Read KITTI poses.txt (3x4 per line).

    Args:
        poses_path: path to KITTI pose txt
        invert_pose:
            - False: interpret each 3x4 line directly as camera pose transform
            - True: interpret each 3x4 line as w2c and invert to get c2w
        make_first_frame_identity:
            normalize trajectory so first frame is identity

    Returns:
        list of 4x4 float32 poses
    """
    with open(poses_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    poses = []
    for line in lines:
        vals = np.array([float(x) for x in line.split()], dtype=np.float64).reshape(3, 4)
        T = np.eye(4, dtype=np.float64)
        T[:3, :4] = vals

        if invert_pose:
            T = np.linalg.inv(T)

        poses.append(T.astype(np.float32))

    if not poses:
        return poses

    if make_first_frame_identity:
        first_inv = np.linalg.inv(poses[0])
        poses = [(first_inv @ p).astype(np.float32) for p in poses]

    return poses


def resize_image_and_intrinsics_keep_aspect(
    image,
    depth,
    intrinsic,
    target_long_side=None,
    interpolation=cv2.INTER_LINEAR,
):
    """
    Resize while preserving aspect ratio.
    Intrinsics are scaled consistently.

    Args:
        image: HxWx3
        depth: HxW
        intrinsic: 3x3
        target_long_side: int or None

    Returns:
        resized_image, resized_depth, resized_intrinsic
    """
    if target_long_side is None:
        return image, depth, intrinsic

    h, w = image.shape[:2]
    long_side = max(h, w)
    if long_side == target_long_side:
        return image, depth, intrinsic

    scale = float(target_long_side) / float(long_side)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    image_resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    depth_resized = cv2.resize(depth, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    K = intrinsic.copy().astype(np.float32)
    K[0, 0] *= scale
    K[1, 1] *= scale
    K[0, 2] *= scale
    K[1, 2] *= scale

    return image_resized, depth_resized, K


class SLAM_KITTI(BaseViewGraphDataset):
    """
    KITTI Odometry dataset for SLAM evaluation.

    Recommended debug settings:
        - avoid square resize like (224, 224)
        - use keep_aspect_resize_long_side=1216 or similar
        - compare invert_pose_gt=False vs True
    """

    def __init__(
        self,
        path_to_sequence,
        resolution=None,
        camera="image_2",
        invert_pose_gt=False,
        keep_first_frame_identity=True,
        keep_aspect_resize_long_side=None,
        use_crop_resize_helper=False,
    ):
    # BaseViewGraphDataset requires a non-None resolution.
    # If user passes None, provide a harmless placeholder.
        base_resolution = resolution if resolution is not None else (1241, 376)
        super().__init__(resolution=base_resolution)

        self.resolution = resolution
        self.camera = camera
        self.input_folder = path_to_sequence.rstrip("/")
        self.invert_pose_gt = invert_pose_gt
        self.keep_first_frame_identity = keep_first_frame_identity
        self.keep_aspect_resize_long_side = keep_aspect_resize_long_side
        self.use_crop_resize_helper = use_crop_resize_helper

        self.color_paths = self._load_image_list()
        self.n_img = len(self.color_paths)

        self.intri = read_calib_kitti(osp.join(self.input_folder, "calib.txt"))

        pose_file = self._poses_path()
        if osp.isfile(pose_file):
            self.poses = read_poses_kitti(
                pose_file,
                invert_pose=self.invert_pose_gt,
                make_first_frame_identity=self.keep_first_frame_identity,
            )
            if len(self.poses) != self.n_img:
                if len(self.poses) < self.n_img:
                    self.color_paths = self.color_paths[:len(self.poses)]
                    self.n_img = len(self.poses)
                else:
                    self.poses = self.poses[:self.n_img]
        else:
            self.poses = [np.eye(4, dtype=np.float32) for _ in range(self.n_img)]

    def _poses_path(self):
        base = osp.dirname(self.input_folder)         # .../sequences
        seq = osp.basename(self.input_folder)         # 00
        return osp.normpath(osp.join(base, "..", "poses", f"{seq}.txt"))

    def _load_image_list(self):
        img_dir = osp.join(self.input_folder, self.camera)
        paths = sorted(glob.glob(osp.join(img_dir, "*.png")))
        if not paths:
            paths = sorted(glob.glob(osp.join(img_dir, "*.jpg")))
        if not paths:
            raise FileNotFoundError(f"No images under {img_dir}")
        return paths

    def _prepare_image_depth_intrinsic(self, rgb_image, depthmap, intrinsic):
        """
        Safer preprocessing path for KITTI debugging.
        """
        if self.use_crop_resize_helper:
            if self.resolution is None:
                return rgb_image, depthmap, intrinsic
            rgb_image, depthmap, intrinsic = self._crop_resize_if_necessary(
                rgb_image,
                depthmap,
                intrinsic,
                self.resolution,
                w_edge=10,
                h_edge=10,
            )
            return rgb_image, depthmap, intrinsic

        # recommended path: keep aspect ratio
        rgb_image, depthmap, intrinsic = resize_image_and_intrinsics_keep_aspect(
            rgb_image,
            depthmap,
            intrinsic,
            target_long_side=self.keep_aspect_resize_long_side,
            interpolation=cv2.INTER_LINEAR,
        )
        return rgb_image, depthmap, intrinsic

    def __getitem__(self, i):
        value = munch.Munch()

        camera_pose = self.poses[i].astype(np.float32)
        rgb_image = imread_cv2(self.color_paths[i])

        h, w = rgb_image.shape[:2]
        depthmap = np.zeros((h, w), dtype=np.float32)

        intrinsic = self.intri.copy().astype(np.float32)
        rgb_image, depthmap, intrinsic = self._prepare_image_depth_intrinsic(
            rgb_image, depthmap, intrinsic
        )

        img_norm = tvf.Compose([
            tvf.ToTensor(),
            tvf.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        img_gray = tvf.Compose([
            tvf.ToTensor(),
            tvf.Grayscale(num_output_channels=1),
        ])

        value["gray"] = img_gray(rgb_image)
        value["rgb"] = img_norm(rgb_image)
        value["depth"] = depthmap
        value["intrinsic"] = intrinsic
        value["camera_pose"] = camera_pose
        value["pts3d_cam"] = np.zeros((*depthmap.shape, 3), dtype=np.float32)
        value["img_name"] = osp.basename(self.color_paths[i])

        return value

    def __len__(self):
        return self.n_img
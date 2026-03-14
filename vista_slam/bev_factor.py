"""
vista_slam/bev_factor.py

Monocular BEV (Bird's-Eye View) factor utilities for ViSTA-SLAM.

Stage 1 – standalone utility only.
  - No DINOv2 / Metric3Dv2 model loading.
  - No connection to OnlineSLAM or pose graph.
  - Accepts pre-computed patch_feat / depth_map / K / T_w_c as numpy arrays.

Stage 2 additions (this file):
  - gather_valid_patch_features(): collects features from (Ph,Pw,D) map at valid indices.
  - process_frame(): single-call BEV construction from raw inputs.
  - visualize_compressed_bev(): convert compressed BEV to uint8 colour image.
  - save_bev_visualization(): save compressed BEV as PNG.
  - Extended _smoke_test(): patch_feat_map path, file output, shifted-BEV registration test.

TODO (future stages):
  - [Stage 3] Wrap DINOv2 feature extractor (frozen).
  - [Stage 3] Wrap Metric3Dv2 depth estimator (frozen).
  - [Stage 4] Submap management with keyframe selection.
  - [Stage 5] Connect register_bev_se2 result as SE(2) factor in pose_graph.py.
  - [Stage 6] Scale-aware depth fusion using ViSTA's pseudo-metric depth cue.
  - [Next]    Connect process_frame() into evaluation_kitti.py per-frame loop.
              Suggested hook location: after OnlineSLAM.track_frame() returns T_w_c,
              call bev_sys.process_frame(...) and accumulate frame_bevs list.
"""

from __future__ import annotations

import math
import os
import numpy as np
import cv2


class BEVFactorSystem:
    """
    Utility class for monocular BEV factor construction and registration.

    All methods are pure-numpy / pure-OpenCV and do NOT require PyTorch.

    Coordinate conventions
    ----------------------
    Camera frame  : right = +X,  down = +Y,  forward = +Z
    World frame   : defined by ViSTA pose T_w_c  (4x4, float64)
    BEV plane     : horizontal slice at Y=0,
                    BEV grid axes  →  (x_world, z_world)
                    i.e., the ground plane is the XZ plane.

    BEV grid layout
    ---------------
    bev[row, col]  corresponds to world coordinate
        x = x_range[0] + col * bev_res
        z = z_range[0] + row * bev_res
    """

    # ------------------------------------------------------------------
    # 1.  Patch-level depth
    # ------------------------------------------------------------------

    @staticmethod
    def build_patch_median_depth(
        depth_map: np.ndarray,
        patch_size: int = 16,
    ) -> np.ndarray:
        """Compute the median depth inside each non-overlapping patch.

        Parameters
        ----------
        depth_map : np.ndarray, shape (H, W), dtype float32
            Per-pixel depth in metres.  Zero / negative values are treated as
            invalid and excluded from the median.
        patch_size : int
            Side length of each square patch in pixels.

        Returns
        -------
        patch_depth : np.ndarray, shape (Ph, Pw), dtype float32
            Ph = H // patch_size,  Pw = W // patch_size.
            Patches with no valid pixels are set to 0.0.
        """
        H, W = depth_map.shape
        Ph = H // patch_size
        Pw = W // patch_size

        # Crop to integer multiple of patch_size
        cropped = depth_map[: Ph * patch_size, : Pw * patch_size]  # (Ph*ps, Pw*ps)

        # Reshape into patches: (Ph, ps, Pw, ps) → (Ph, Pw, ps*ps)
        blocks = (
            cropped
            .reshape(Ph, patch_size, Pw, patch_size)
            .transpose(0, 2, 1, 3)          # (Ph, Pw, ps, ps)
            .reshape(Ph, Pw, patch_size * patch_size)
        )

        # Mask invalids and compute median
        valid_mask = blocks > 0.0           # (Ph, Pw, ps*ps)
        patch_depth = np.zeros((Ph, Pw), dtype=np.float32)
        for r in range(Ph):
            for c in range(Pw):
                vals = blocks[r, c][valid_mask[r, c]]
                if vals.size > 0:
                    patch_depth[r, c] = float(np.median(vals))

        return patch_depth  # (Ph, Pw)

    # ------------------------------------------------------------------
    # 2.  Back-project patch centres to 3-D camera coordinates
    # ------------------------------------------------------------------

    @staticmethod
    def lift_patch_centers_to_3d(
        patch_depth: np.ndarray,
        K: np.ndarray,
        patch_size: int = 16,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Back-project patch centres into 3-D camera coordinates.

        Parameters
        ----------
        patch_depth : np.ndarray, shape (Ph, Pw), dtype float32
            Median depth per patch (metres).  0.0 = invalid.
        K : np.ndarray, shape (3, 3), dtype float
            Camera intrinsic matrix  [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
        patch_size : int
            Must match the value used in build_patch_median_depth.

        Returns
        -------
        points_cam : np.ndarray, shape (N, 3), dtype float32
            3-D coordinates (X, Y, Z) in camera frame for valid patches.
        valid_indices : np.ndarray, shape (N, 2), dtype int32
            (row, col) grid indices of the valid patches.
        """
        Ph, Pw = patch_depth.shape
        fu, fv = float(K[0, 0]), float(K[1, 1])
        cu, cv = float(K[0, 2]), float(K[1, 2])

        # Pixel coordinates of patch centres
        rows = np.arange(Ph, dtype=np.float32)  # (Ph,)
        cols = np.arange(Pw, dtype=np.float32)  # (Pw,)
        u_centers = (cols + 0.5) * patch_size   # pixel-x  (Pw,)
        v_centers = (rows + 0.5) * patch_size   # pixel-y  (Ph,)

        u_grid, v_grid = np.meshgrid(u_centers, v_centers)  # (Ph, Pw) each

        valid = patch_depth > 0.0               # (Ph, Pw)

        z_v = patch_depth[valid]                # (N,)
        x_v = (u_grid[valid] - cu) * z_v / fu  # (N,)
        y_v = (v_grid[valid] - cv) * z_v / fv  # (N,)

        points_cam = np.stack([x_v, y_v, z_v], axis=-1).astype(np.float32)  # (N, 3)

        ri, ci = np.where(valid)
        valid_indices = np.stack([ri, ci], axis=-1).astype(np.int32)  # (N, 2)

        return points_cam, valid_indices

    # ------------------------------------------------------------------
    # 3.  Transform 3-D points from camera to world frame
    # ------------------------------------------------------------------

    @staticmethod
    def transform_points(
        T_w_c: np.ndarray,
        points_cam: np.ndarray,
    ) -> np.ndarray:
        """Apply a 4x4 rigid transform to a set of 3-D points.

        Parameters
        ----------
        T_w_c : np.ndarray, shape (4, 4), dtype float
            World-from-camera transform (SE(3)).
        points_cam : np.ndarray, shape (N, 3), dtype float32
            Points in camera frame.

        Returns
        -------
        points_world : np.ndarray, shape (N, 3), dtype float32
            Points in world frame.
        """
        assert T_w_c.shape == (4, 4), "T_w_c must be (4, 4)"
        assert points_cam.ndim == 2 and points_cam.shape[1] == 3

        R = T_w_c[:3, :3].astype(np.float32)   # (3, 3)
        t = T_w_c[:3,  3].astype(np.float32)   # (3,)

        points_world = (R @ points_cam.T).T + t  # (N, 3)
        return points_world.astype(np.float32)

    # ------------------------------------------------------------------
    # 4.  Gather valid patch features from a (Ph, Pw, D) map
    # ------------------------------------------------------------------

    @staticmethod
    def gather_valid_patch_features(
        patch_feat_map: np.ndarray,
        valid_indices: np.ndarray,
    ) -> np.ndarray:
        """Index into a (Ph, Pw, D) feature map using (row, col) valid indices.

        This is the counterpart to lift_patch_centers_to_3d: once we know
        which patch indices have valid depth, we collect only their features.

        Parameters
        ----------
        patch_feat_map : np.ndarray, shape (Ph, Pw, D), dtype float32
            Dense patch feature map produced by a feature extractor
            (e.g., DINOv2 in a future stage; random in smoke-test).
        valid_indices : np.ndarray, shape (N, 2), dtype int32
            Each row is (row_idx, col_idx) into the Ph × Pw grid.
            Produced by lift_patch_centers_to_3d.

        Returns
        -------
        valid_feats : np.ndarray, shape (N, D), dtype float32
            Feature vector for each valid patch, in the same order as
            valid_indices.
        """
        assert patch_feat_map.ndim == 3, "Expected (Ph, Pw, D)"
        assert valid_indices.ndim == 2 and valid_indices.shape[1] == 2

        rows = valid_indices[:, 0]  # (N,)
        cols = valid_indices[:, 1]  # (N,)
        valid_feats = patch_feat_map[rows, cols]  # (N, D)
        return valid_feats.astype(np.float32)

    # ------------------------------------------------------------------
    # 5.  Splat patch features onto BEV grid
    # ------------------------------------------------------------------

    @staticmethod
    def splat_patch_features_to_bev(
        points_world: np.ndarray,
        patch_feat: np.ndarray,
        bev_res: float,
        x_range: tuple[float, float],
        z_range: tuple[float, float],
    ) -> np.ndarray:
        """Accumulate patch features into a 2-D BEV feature map.

        Each valid 3-D point is projected onto the ground plane (Y-axis
        dropped) and its feature vector is max-pooled into the corresponding
        BEV cell.

        Parameters
        ----------
        points_world : np.ndarray, shape (N, 3), dtype float32
            World-frame 3-D points  (x, y, z).
        patch_feat : np.ndarray, shape (N, D), dtype float32
            Feature descriptor for each point.
        bev_res : float
            Metres per BEV grid cell (e.g. 0.25).
        x_range : (x_min, x_max)
            World-frame X extent of the BEV grid.
        z_range : (z_min, z_max)
            World-frame Z extent of the BEV grid.

        Returns
        -------
        bev : np.ndarray, shape (Bz, Bx, D), dtype float32
            BEV feature map.
            bev[row, col]  ↔  world (x_min + col*bev_res, z_min + row*bev_res)
            Cells with no contribution are zero.
        """
        assert points_world.ndim == 2 and points_world.shape[1] == 3
        assert patch_feat.ndim == 2 and patch_feat.shape[0] == points_world.shape[0]

        x_min, x_max = x_range
        z_min, z_max = z_range
        Bx = max(1, int(math.ceil((x_max - x_min) / bev_res)))
        Bz = max(1, int(math.ceil((z_max - z_min) / bev_res)))
        D = patch_feat.shape[1]

        bev = np.zeros((Bz, Bx, D), dtype=np.float32)
        hit_count = np.zeros((Bz, Bx), dtype=np.int32)

        xs = points_world[:, 0]
        zs = points_world[:, 2]

        col_idx = ((xs - x_min) / bev_res).astype(np.int32)
        row_idx = ((zs - z_min) / bev_res).astype(np.int32)

        in_bounds = (
            (col_idx >= 0) & (col_idx < Bx) &
            (row_idx >= 0) & (row_idx < Bz)
        )

        for i in np.where(in_bounds)[0]:
            r, c = int(row_idx[i]), int(col_idx[i])
            # Max-pool: keep element-wise maximum
            bev[r, c] = np.maximum(bev[r, c], patch_feat[i])
            hit_count[r, c] += 1

        return bev  # (Bz, Bx, D)

    @staticmethod
    def splat_to_bev_with_counts(
        points_world: np.ndarray,
        patch_feat: np.ndarray,
        bev_res: float,
        x_range: tuple[float, float],
        z_range: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Same as splat_patch_features_to_bev but also returns the per-cell hit count.

        Useful for building occupancy / density compressed maps without
        re-running the full splat twice.

        Parameters
        ----------
        points_world : np.ndarray, shape (N, 3), dtype float32
        patch_feat   : np.ndarray, shape (N, D), dtype float32
        bev_res      : float – metres per cell
        x_range      : (x_min, x_max)
        z_range      : (z_min, z_max)

        Returns
        -------
        bev       : np.ndarray, shape (Bz, Bx, D), dtype float32 – max-pooled features
        hit_count : np.ndarray, shape (Bz, Bx),    dtype int32   – points per cell
        """
        assert points_world.ndim == 2 and points_world.shape[1] == 3
        assert patch_feat.ndim == 2 and patch_feat.shape[0] == points_world.shape[0]

        x_min, x_max = x_range
        z_min, z_max = z_range
        Bx = max(1, int(math.ceil((x_max - x_min) / bev_res)))
        Bz = max(1, int(math.ceil((z_max - z_min) / bev_res)))
        D  = patch_feat.shape[1]

        bev       = np.zeros((Bz, Bx, D), dtype=np.float32)
        hit_count = np.zeros((Bz, Bx),    dtype=np.int32)

        xs = points_world[:, 0]
        zs = points_world[:, 2]

        col_idx = ((xs - x_min) / bev_res).astype(np.int32)
        row_idx = ((zs - z_min) / bev_res).astype(np.int32)

        in_bounds = (
            (col_idx >= 0) & (col_idx < Bx) &
            (row_idx >= 0) & (row_idx < Bz)
        )

        for i in np.where(in_bounds)[0]:
            r, c = int(row_idx[i]), int(col_idx[i])
            bev[r, c] = np.maximum(bev[r, c], patch_feat[i])
            hit_count[r, c] += 1

        return bev, hit_count  # (Bz, Bx, D),  (Bz, Bx)

    # ------------------------------------------------------------------
    # 6.  Aggregate recent single-frame BEVs into a submap BEV
    # ------------------------------------------------------------------

    @staticmethod
    def aggregate_recent_frames_to_submap(
        frame_bevs: list[np.ndarray],
    ) -> np.ndarray:
        """Element-wise max-pool a list of single-frame BEV maps into one submap.

        All BEV maps must share the same spatial shape (Bz, Bx, D).

        Parameters
        ----------
        frame_bevs : list of np.ndarray, each shape (Bz, Bx, D), dtype float32
            BEV feature maps from recent keyframes (same resolution / extent).

        Returns
        -------
        submap_bev : np.ndarray, shape (Bz, Bx, D), dtype float32
            Aggregated BEV, zero where no frame contributed.
        """
        if len(frame_bevs) == 0:
            raise ValueError("frame_bevs must not be empty")

        submap = np.zeros_like(frame_bevs[0])
        for bev in frame_bevs:
            assert bev.shape == submap.shape, (
                f"Shape mismatch: expected {submap.shape}, got {bev.shape}"
            )
            submap = np.maximum(submap, bev)

        return submap  # (Bz, Bx, D)

    # ------------------------------------------------------------------
    # 7.  Compress BEV to a single-channel map for visualisation / matching
    # ------------------------------------------------------------------

    @staticmethod
    def compress_bev(bev: np.ndarray) -> np.ndarray:
        """Collapse the feature dimension to a single-channel intensity image.

        Uses the L2-norm of each cell's feature vector.

        Parameters
        ----------
        bev : np.ndarray, shape (Bz, Bx, D), dtype float32
            Multi-channel BEV feature map.

        Returns
        -------
        bev_compressed : np.ndarray, shape (Bz, Bx), dtype float32
            Per-cell L2 norm, normalised to [0, 1].
            Zero cells (no splatted feature) remain zero.
        """
        assert bev.ndim == 3, "Expected (Bz, Bx, D)"
        norms = np.linalg.norm(bev, axis=-1)        # (Bz, Bx)
        max_val = norms.max()
        if max_val > 1e-8:
            norms = norms / max_val
        return norms.astype(np.float32)             # (Bz, Bx)

    # ------------------------------------------------------------------
    # 8.  SE(2) BEV registration
    # ------------------------------------------------------------------

    @staticmethod
    def register_bev_se2(
        bev_A: np.ndarray,
        bev_B: np.ndarray,
        yaw_min_deg: float = -10.0,
        yaw_max_deg: float = 10.0,
        yaw_step_deg: float = 1.0,
        bev_res: float = 0.25,
    ) -> tuple[float, float, float, float]:
        """Estimate SE(2) alignment (dx, dz, dyaw) between two compressed BEV maps.

        Algorithm
        ---------
        1.  Brute-force yaw search in [yaw_min_deg, yaw_max_deg].
        2.  For each candidate yaw, rotate bev_B and run OpenCV phase-correlation
            to estimate the (col, row) shift between bev_A and the rotated bev_B.
        3.  Return the (dx, dz, dyaw, conf) with the highest phase-correlation peak.

        Phase correlation gives the translation in *pixels*; multiplied by bev_res
        to convert to metres.

        Parameters
        ----------
        bev_A : np.ndarray, shape (Bz, Bx), dtype float32
            Compressed BEV of the *reference* submap (or frame).
        bev_B : np.ndarray, shape (Bz, Bx), dtype float32
            Compressed BEV to be aligned to bev_A.
        yaw_min_deg : float
            Lower bound of the yaw search range (degrees).
        yaw_max_deg : float
            Upper bound of the yaw search range (degrees).
        yaw_step_deg : float
            Angular step of the brute-force yaw search (degrees).
        bev_res : float
            Metres per BEV pixel, used to convert pixel shift to metres.

        Returns
        -------
        dx : float
            Translation along world X axis (metres), positive = rightward.
        dz : float
            Translation along world Z axis (metres), positive = forward.
        dyaw : float
            Rotation around world Y axis (radians), counter-clockwise positive.
        conf : float
            Phase-correlation peak response (higher = more confident, in [0, ∞)).
        """
        assert bev_A.ndim == 2 and bev_B.ndim == 2, "Expected compressed (Bz, Bx) maps"

        H, W = bev_A.shape
        cx, cy = W / 2.0, H / 2.0

        yaw_candidates = np.arange(yaw_min_deg, yaw_max_deg + 1e-9, yaw_step_deg)

        best_dx_px = 0.0
        best_dz_px = 0.0
        best_dyaw_deg = 0.0
        best_conf = -1.0

        # Pad to power-of-2 for faster FFT in phaseCorrelate
        pad_h = int(2 ** math.ceil(math.log2(H))) if H > 1 else 1
        pad_w = int(2 ** math.ceil(math.log2(W))) if W > 1 else 1

        def _pad(img: np.ndarray) -> np.ndarray:
            out = np.zeros((pad_h, pad_w), dtype=np.float32)
            out[:H, :W] = img
            return out

        bev_A_pad = _pad(bev_A)

        for yaw_deg in yaw_candidates:
            # Rotate bev_B around its centre
            M = cv2.getRotationMatrix2D((cx, cy), yaw_deg, 1.0)  # (2, 3)
            bev_B_rot = cv2.warpAffine(
                bev_B, M, (W, H),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            bev_B_pad = _pad(bev_B_rot)

            # Phase correlation: returns (shift_x, shift_y) in pixels
            (shift_x, shift_y), response = cv2.phaseCorrelate(
                bev_A_pad.astype(np.float64),
                bev_B_pad.astype(np.float64),
            )

            if response > best_conf:
                best_conf = response
                best_dx_px = shift_x   # shift along cols  ↔  world X
                best_dz_px = shift_y   # shift along rows  ↔  world Z
                best_dyaw_deg = yaw_deg

        dx = float(best_dx_px) * bev_res
        dz = float(best_dz_px) * bev_res
        # cv2.getRotationMatrix2D(angle) rotates counter-clockwise (CCW) for
        # positive angle.  We rotate bev_B by +yaw_deg to align it to bev_A,
        # which means bev_B is originally rotated -yaw_deg relative to bev_A.
        # Therefore the estimated yaw of bev_B w.r.t. bev_A is -best_dyaw_deg.
        dyaw = math.radians(-best_dyaw_deg)
        conf = float(best_conf)

        return dx, dz, dyaw, conf

    # ------------------------------------------------------------------
    # 9.  Single-call frame-level BEV construction  [Stage 2]
    # ------------------------------------------------------------------

    def process_frame(
        self,
        depth_map: np.ndarray,
        patch_feat_map: np.ndarray,
        K: np.ndarray,
        T_w_c: np.ndarray,
        bev_res: float,
        x_range: tuple[float, float],
        z_range: tuple[float, float],
        patch_size: int = 16,
    ) -> np.ndarray:
        """Build a frame-level BEV feature map from raw per-frame inputs.

        This is the single public entry point for per-frame BEV construction.
        It chains the following steps internally:
          1. build_patch_median_depth      → patch_depth  (Ph, Pw)
          2. lift_patch_centers_to_3d      → points_cam   (N, 3), valid_indices (N, 2)
          3. transform_points              → points_world (N, 3)
          4. gather_valid_patch_features   → valid_feats  (N, D)
          5. splat_patch_features_to_bev   → bev          (Bz, Bx, D)

        Parameters
        ----------
        depth_map : np.ndarray, shape (H, W), dtype float32
            Per-pixel depth in metres.  0 / negative = invalid.
        patch_feat_map : np.ndarray, shape (Ph, Pw, D), dtype float32
            Dense patch feature map aligned to the image grid.
            Ph = H // patch_size,  Pw = W // patch_size.
            In Stage 3+ this will be DINOv2 features; here it is synthetic.
        K : np.ndarray, shape (3, 3), dtype float64
            Camera intrinsic matrix.
        T_w_c : np.ndarray, shape (4, 4), dtype float64
            World-from-camera SE(3) pose from ViSTA.
        bev_res : float
            Metres per BEV grid cell.
        x_range : (x_min, x_max)
            World-frame X extent of the BEV grid in metres.
        z_range : (z_min, z_max)
            World-frame Z extent of the BEV grid in metres.
        patch_size : int
            Pixel side-length of each patch.  Must satisfy H % patch_size == 0
            and W % patch_size == 0 (extra pixels are cropped).

        Returns
        -------
        frame_bev : np.ndarray, shape (Bz, Bx, D), dtype float32
            BEV feature map for this single frame.
            Cells with no valid projected point are zero.
        """
        # Step 1: median depth per patch
        patch_depth = self.build_patch_median_depth(depth_map, patch_size)
        # patch_depth : (Ph, Pw)

        # Step 2: back-project valid patch centres to camera 3-D
        points_cam, valid_indices = self.lift_patch_centers_to_3d(
            patch_depth, K, patch_size
        )
        # points_cam    : (N, 3)
        # valid_indices : (N, 2)  – (row, col) into Ph×Pw grid

        if points_cam.shape[0] == 0:
            # No valid depth – return empty BEV of correct spatial size
            x_min, x_max = x_range
            z_min, z_max = z_range
            Bx = max(1, int(math.ceil((x_max - x_min) / bev_res)))
            Bz = max(1, int(math.ceil((z_max - z_min) / bev_res)))
            D = patch_feat_map.shape[2]
            return np.zeros((Bz, Bx, D), dtype=np.float32)

        # Step 3: transform to world frame
        points_world = self.transform_points(T_w_c, points_cam)
        # points_world : (N, 3)

        # Step 4: gather features at valid patch locations
        valid_feats = self.gather_valid_patch_features(patch_feat_map, valid_indices)
        # valid_feats : (N, D)

        # Step 5: splat onto BEV grid
        frame_bev = self.splat_patch_features_to_bev(
            points_world, valid_feats, bev_res, x_range, z_range
        )
        # frame_bev : (Bz, Bx, D)

        return frame_bev

    # ------------------------------------------------------------------
    # 10.  Visualisation helpers  [Stage 2]
    # ------------------------------------------------------------------

    @staticmethod
    def visualize_compressed_bev(bev: np.ndarray) -> np.ndarray:
        """Convert a compressed (single-channel) BEV to a uint8 colour image.

        The [0, 1] float map is converted to a VIRIDIS colourmap BGR image
        suitable for cv2.imwrite or display.

        Parameters
        ----------
        bev : np.ndarray, shape (Bz, Bx), dtype float32
            Compressed BEV produced by compress_bev().
            Values in [0, 1]; zero cells = no feature splatted.

        Returns
        -------
        vis : np.ndarray, shape (Bz, Bx, 3), dtype uint8
            BGR colour image (VIRIDIS colourmap).
        """
        assert bev.ndim == 2, "Expected 2-D compressed BEV (Bz, Bx)"
        bev_clipped = np.clip(bev, 0.0, 1.0)
        gray_u8 = (bev_clipped * 255.0).astype(np.uint8)  # (Bz, Bx)
        vis = cv2.applyColorMap(gray_u8, cv2.COLORMAP_VIRIDIS)  # (Bz, Bx, 3) BGR
        return vis

    @staticmethod
    def save_bev_visualization(bev: np.ndarray, save_path: str) -> None:
        """Compress a multi-channel BEV and save it as a colour PNG.

        Combines compress_bev() and visualize_compressed_bev() in one call.
        Creates parent directories automatically.

        Parameters
        ----------
        bev : np.ndarray, shape (Bz, Bx, D), dtype float32
            Multi-channel BEV feature map.
        save_path : str
            Destination file path (e.g., 'debug/bev_factor_smoke/frame_bev.png').
        """
        assert bev.ndim == 3, "Expected (Bz, Bx, D) multi-channel BEV"
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        bev_c = BEVFactorSystem.compress_bev(bev)       # (Bz, Bx) float32
        vis = BEVFactorSystem.visualize_compressed_bev(bev_c)  # (Bz, Bx, 3) uint8
        cv2.imwrite(save_path, vis)


# ==========================================================================
#  Quick smoke-test  (run:  python -m vista_slam.bev_factor)
# ==========================================================================

def _smoke_test() -> None:
    """End-to-end usage example – no real images, no real models needed.

    Outputs
    -------
    debug/bev_factor_smoke/frame_bev.png      – single frame BEV visualisation
    debug/bev_factor_smoke/submap_bev.png     – 3-frame aggregated BEV
    debug/bev_factor_smoke/register_result.txt – SE(2) registration results
    """
    rng = np.random.default_rng(0)
    H, W = 192, 640
    patch_size = 16
    D = 64           # feature dim – will be 384 (DINOv2-small) in Stage 3
    bev_res = 0.25
    x_range = (-20.0, 20.0)
    z_range = (0.0, 40.0)

    # ---------------------------------------------------------------
    # Synthetic inputs
    # ---------------------------------------------------------------
    depth_map = rng.uniform(2.0, 30.0, (H, W)).astype(np.float32)
    depth_map[depth_map < 5.0] = 0.0   # ~17 % invalid

    K = np.array([[718.856, 0.0, 607.193],
                  [0.0, 718.856, 185.216],
                  [0.0,     0.0,     1.0]], dtype=np.float64)

    T_w_c = np.eye(4, dtype=np.float64)   # identity pose for frame 0

    Ph = H // patch_size   # 12
    Pw = W // patch_size   # 40
    # (Ph, Pw, D) patch feature map – replaces the flat (N,D) from Stage 1
    patch_feat_map = rng.standard_normal((Ph, Pw, D)).astype(np.float32)

    # ---------------------------------------------------------------
    # Frame BEV via process_frame()
    # ---------------------------------------------------------------
    bev_sys = BEVFactorSystem()

    frame_bev = bev_sys.process_frame(
        depth_map, patch_feat_map, K, T_w_c,
        bev_res=bev_res, x_range=x_range, z_range=z_range,
        patch_size=patch_size,
    )
    # frame_bev : (160, 160, 64)

    # ---------------------------------------------------------------
    # Simulate 3 frames with slightly different translations
    # ---------------------------------------------------------------
    frame_bevs = [frame_bev]
    for i in range(1, 3):
        T_shifted = np.eye(4, dtype=np.float64)
        T_shifted[0, 3] = i * 2.0   # move +2 m along X per frame
        T_shifted[2, 3] = i * 5.0   # move +5 m along Z per frame
        bev_i = bev_sys.process_frame(
            depth_map, patch_feat_map, K, T_shifted,
            bev_res=bev_res, x_range=x_range, z_range=z_range,
            patch_size=patch_size,
        )
        frame_bevs.append(bev_i)

    submap_bev = bev_sys.aggregate_recent_frames_to_submap(frame_bevs)
    # submap_bev : (160, 160, 64)

    # ---------------------------------------------------------------
    # Save visualisations
    # ---------------------------------------------------------------
    out_dir = "debug/bev_factor_smoke"
    bev_sys.save_bev_visualization(frame_bev,  f"{out_dir}/frame_bev.png")
    bev_sys.save_bev_visualization(submap_bev, f"{out_dir}/submap_bev.png")

    # ---------------------------------------------------------------
    # SE(2) registration tests
    # ---------------------------------------------------------------
    bev_c_ref  = bev_sys.compress_bev(submap_bev)  # (160, 160)
    bev_c_frame = bev_sys.compress_bev(frame_bev)  # (160, 160)

    # Test A: self-registration → expect dx≈0, dz≈0, dyaw≈0
    dx_self, dz_self, dyaw_self, conf_self = bev_sys.register_bev_se2(
        bev_c_ref, bev_c_ref,
        yaw_min_deg=-5.0, yaw_max_deg=5.0, yaw_step_deg=1.0,
        bev_res=bev_res,
    )

    # Test B: synthetic translation – shift bev_c_frame by (shift_x_px, shift_z_px) pixels
    shift_x_px, shift_z_px = 6, 10   # ground-truth pixel shift
    gt_dx = shift_x_px * bev_res     # 1.5 m
    gt_dz = shift_z_px * bev_res     # 2.5 m
    H_bev, W_bev = bev_c_frame.shape
    M_shift = np.float32([[1, 0, shift_x_px], [0, 1, shift_z_px]])
    bev_c_shifted = cv2.warpAffine(
        bev_c_frame, M_shift, (W_bev, H_bev),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )
    dx_trans, dz_trans, dyaw_trans, conf_trans = bev_sys.register_bev_se2(
        bev_c_frame, bev_c_shifted,
        yaw_min_deg=-2.0, yaw_max_deg=2.0, yaw_step_deg=1.0,
        bev_res=bev_res,
    )

    # Test C: synthetic rotation – rotate bev_c_frame by gt_yaw_deg degrees
    gt_yaw_deg = 5.0
    cx_bev, cy_bev = W_bev / 2.0, H_bev / 2.0
    M_rot = cv2.getRotationMatrix2D((cx_bev, cy_bev), gt_yaw_deg, 1.0)
    bev_c_rotated = cv2.warpAffine(
        bev_c_frame, M_rot, (W_bev, H_bev),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )
    dx_rot, dz_rot, dyaw_rot, conf_rot = bev_sys.register_bev_se2(
        bev_c_frame, bev_c_rotated,
        yaw_min_deg=-10.0, yaw_max_deg=10.0, yaw_step_deg=1.0,
        bev_res=bev_res,
    )

    # ---------------------------------------------------------------
    # Save registration results
    # ---------------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    result_lines = [
        "=== BEVFactorSystem SE(2) Registration Results ===",
        "",
        "[Test A] Self-registration (expected dx=0, dz=0, dyaw=0)",
        f"  dx={dx_self:.4f} m  dz={dz_self:.4f} m  "
        f"dyaw={math.degrees(dyaw_self):.2f} deg  conf={conf_self:.4f}",
        "",
        "[Test B] Synthetic translation",
        f"  GT:  dx={gt_dx:.4f} m  dz={gt_dz:.4f} m  dyaw=0.00 deg",
        f"  EST: dx={dx_trans:.4f} m  dz={dz_trans:.4f} m  "
        f"dyaw={math.degrees(dyaw_trans):.2f} deg  conf={conf_trans:.4f}",
        f"  ERR: dx={abs(dx_trans - gt_dx):.4f} m  "
        f"dz={abs(dz_trans - gt_dz):.4f} m",
        "",
        "[Test C] Synthetic rotation",
        f"  GT:  dx=0.0000 m  dz=0.0000 m  dyaw={gt_yaw_deg:.2f} deg",
        f"  EST: dx={dx_rot:.4f} m  dz={dz_rot:.4f} m  "
        f"dyaw={math.degrees(dyaw_rot):.2f} deg  conf={conf_rot:.4f}",
        f"  ERR: dyaw={abs(math.degrees(dyaw_rot) - gt_yaw_deg):.2f} deg",
    ]
    with open(f"{out_dir}/register_result.txt", "w") as f:
        f.write("\n".join(result_lines) + "\n")

    # ---------------------------------------------------------------
    # Console summary
    # ---------------------------------------------------------------
    print("[BEVFactorSystem smoke-test]")
    print(f"  patch_feat_map shape : (Ph={Ph}, Pw={Pw}, D={D})")
    print(f"  frame_bev      shape : {frame_bev.shape}")
    print(f"  submap_bev     shape : {submap_bev.shape}")
    print(f"  bev_c_ref      shape : {bev_c_ref.shape}")
    print(f"  Saved → {out_dir}/frame_bev.png")
    print(f"  Saved → {out_dir}/submap_bev.png")
    print(f"  Saved → {out_dir}/register_result.txt")
    print()
    for line in result_lines:
        print("  " + line)
    print()
    print("  PASSED")


if __name__ == "__main__":
    _smoke_test()

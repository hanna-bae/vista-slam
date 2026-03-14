"""
KITTI Odometry evaluation for vista-slam  –  with monocular BEV debug output.

Stage 5: real / preloaded Metric3Dv2 depth integration.
  - depth source selectable: metric3d / preload / fallback(gradient)
  - DepthProvider class separates depth logic from BEV pipeline
  - depth viz + patch-depth viz saved per frame
  - registration log records depth_source per run

Stage constraints (what is NOT done here):
  - slam.py is NOT modified
  - No pose graph factor is inserted
  - DINOv2 is NOT connected (patch feature stays as RGB mean)

TODO: replace placeholder patch feature with DINOv2
TODO: move DepthProvider into separate reusable module (vista_slam/depth_provider.py)
TODO: integrate BEV factor into OnlineSLAM graph

Examples:
  # preload mode (npy depth pre-computed externally, e.g. from Metric3Dv2 offline)
  python evaluation_kitti_bev.py --config configs/kitti.yaml \\
      --dataset_folder /path/to/kitti/dataset \\
      --output output/kitti_bev_preload \\
      --bev_depth_mode preload \\
      --bev_depth_root /path/to/precomputed_depth/sequences/00 \\
      --bev_reg_mode density --bev_submap_len 20 --bev_res 1.0

  # fallback mode (gradient pseudo depth – fast, no model needed)
  python evaluation_kitti_bev.py --config configs/kitti.yaml \\
      --dataset_folder /path/to/kitti/dataset \\
      --output output/kitti_bev_fallback \\
      --bev_depth_mode fallback \\
      --bev_reg_mode density --bev_submap_len 20 --bev_res 1.0

  # metric3d mode (Metric3Dv2 online inference inside docker with weights)
  python evaluation_kitti_bev.py --config configs/kitti.yaml \\
      --dataset_folder /path/to/kitti/dataset \\
      --output output/kitti_bev_metric3d \\
      --bev_depth_mode metric3d \\
      --metric3d_ckpt /path/to/metric3dv2_weights.pth \\
      --bev_reg_mode density --bev_submap_len 20 --bev_res 1.0
"""

if __name__ == "__main__":
    import argparse
    import math
    import os
    import yaml
    import munch
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(
        description="KITTI Odometry evaluation for vista-slam (with Metric3Dv2 depth)"
    )

    # ---- standard evaluation args (unchanged) ----
    parser.add_argument("--config", type=str, default="configs/kitti.yaml")
    parser.add_argument("--dataset_folder", type=str, required=True,
                        help="KITTI Odometry root (contains sequences/ and poses/)")
    parser.add_argument("--output", type=str, help="Output folder")
    parser.add_argument("--sequences", type=str, nargs="+", default=["00"])
    parser.add_argument("--camera", type=str, default="image_2",
                        choices=["image_2", "image_3"])
    parser.add_argument("--first_n", type=int, default=500)
    parser.add_argument("--invert_est_pose", action="store_true")

    # ---- BEV grid args ----
    parser.add_argument("--bev_res", type=float, default=1.0,
                        help="BEV grid resolution [m/pixel] (default: 1.0)")
    parser.add_argument("--bev_xmin", type=float, default=-200.0)
    parser.add_argument("--bev_xmax", type=float, default=300.0)
    parser.add_argument("--bev_zmin", type=float, default=0.0)
    parser.add_argument("--bev_zmax", type=float, default=350.0)

    # ---- BEV submap / save args ----
    parser.add_argument("--bev_submap_len", type=int, default=20)
    parser.add_argument("--bev_save_every", type=int, default=10)

    # ---- Registration mode ----
    parser.add_argument("--bev_reg_mode", type=str, default="density",
                        choices=["feature_norm", "occupancy", "density"])

    # ---- Depth source args (Stage 5) ----
    parser.add_argument(
        "--bev_depth_mode",
        type=str,
        default="fallback",
        choices=["metric3d", "preload", "fallback"],
        help=(
            "Depth source for BEV construction:\n"
            "  metric3d – online Metric3Dv2 inference (requires --metric3d_ckpt)\n"
            "  preload  – load pre-computed depth from --bev_depth_root\n"
            "             expected file: {bev_depth_root}/{frame_idx:06d}.npy  (H,W float32 metres)\n"
            "             fallback to gradient depth if file not found\n"
            "  fallback – gradient-magnitude pseudo depth (no model, no file)\n"
            "(default: fallback)"
        ),
    )
    parser.add_argument(
        "--bev_depth_root",
        type=str,
        default=None,
        help=(
            "Root folder containing pre-computed depth maps for 'preload' mode.\n"
            "Expected layout:  {bev_depth_root}/{frame_idx:06d}.npy\n"
            "  e.g.  --bev_depth_root /data/kitti_metric3d_depth/sequences/00"
        ),
    )
    parser.add_argument(
        "--metric3d_ckpt",
        type=str,
        default=None,
        help="Path to Metric3Dv2 checkpoint .pth for 'metric3d' mode.",
    )
    parser.add_argument(
        "--metric3d_backbone",
        type=str,
        default="vit-small",
        choices=["vit-small", "vit-large", "convnext-large"],
        help="Metric3Dv2 backbone variant (default: vit-small)",
    )
    parser.add_argument(
        "--depth_save_every",
        type=int,
        default=20,
        help="Save raw depth + patch-depth PNG every N frames (default: 20)",
    )

    # ---- Registration yaw search ----
    parser.add_argument("--yaw_min", type=float, default=-10.0)
    parser.add_argument("--yaw_max", type=float, default=10.0)
    parser.add_argument("--yaw_step", type=float, default=1.0)
    parser.add_argument("--conf_warn_thresh", type=float, default=0.05)

    args = parser.parse_args()

    # ---- load config ----
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    if args.output is not None:
        cfg["output_dir"] = args.output
    cfg["dataset_folder"] = os.path.abspath(args.dataset_folder)
    cfg = munch.Munch(cfg)

    import cv2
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
    from vista_slam.bev_factor import BEVFactorSystem

    print = print_msg

    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    cudnn.benchmark = True

    # ------------------------------------------------------------------
    # BEV constants
    # ------------------------------------------------------------------
    BEV_PATCH_SIZE  = 16
    BEV_RES         = args.bev_res
    BEV_X_RANGE     = (args.bev_xmin, args.bev_xmax)
    BEV_Z_RANGE     = (args.bev_zmin, args.bev_zmax)
    SUBMAP_LEN      = args.bev_submap_len
    BEV_SAVE_EVERY  = args.bev_save_every
    DEPTH_SAVE_EVERY= args.depth_save_every
    REG_MODE        = args.bev_reg_mode
    DEPTH_MODE      = args.bev_depth_mode
    CONF_WARN       = args.conf_warn_thresh

    BEV_BX = max(1, int(math.ceil((BEV_X_RANGE[1] - BEV_X_RANGE[0]) / BEV_RES)))
    BEV_BZ = max(1, int(math.ceil((BEV_Z_RANGE[1] - BEV_Z_RANGE[0]) / BEV_RES)))
    BOUNDARY_X_M = (BEV_BX / 2) * BEV_RES
    BOUNDARY_Z_M = (BEV_BZ / 2) * BEV_RES

    bev_sys = BEVFactorSystem()

    # ==================================================================
    # DepthProvider  – centralised depth source abstraction
    # ==================================================================

    class DepthProvider:
        """Uniform interface for obtaining per-frame metric depth maps.

        Three backends:
          "metric3d" – online Metric3Dv2 inference via the model loaded at init.
          "preload"   – read pre-computed .npy files from a root folder;
                        fall back to gradient depth if file is absent.
          "fallback"  – gradient-magnitude pseudo depth (no model, no file).

        All backends return a float32 (H, W) depth map in metres with
        positive values for valid depth and 0 / negative for invalid.

        TODO: move this class into vista_slam/depth_provider.py for reuse
              across evaluation scripts.
        """

        def __init__(self, mode: str, depth_root: str | None,
                     ckpt_path: str | None, backbone: str):
            self.mode       = mode
            self.depth_root = depth_root
            self._model     = None   # Metric3Dv2 model handle (lazy-loaded)
            self._ckpt      = ckpt_path
            self._backbone  = backbone
            self._missing_files: list[str] = []   # track fallbacks in preload mode

            if mode == "metric3d":
                self._model = self._load_metric3d(ckpt_path, backbone)

        # ------------------------------------------------------------------
        # Public API
        # ------------------------------------------------------------------

        def get_depth(
            self,
            rgb_hwc: np.ndarray,
            frame_idx: int,
            seq: str,
        ) -> tuple[np.ndarray, str]:
            """Return (depth_map, source_label).

            Parameters
            ----------
            rgb_hwc   : (H, W, 3) uint8 BGR
            frame_idx : 0-based frame index within the sequence slice
            seq       : sequence id string, e.g. "00"

            Returns
            -------
            depth_map    : (H, W) float32, metres, valid > 0
            source_label : human-readable string for logs
                           e.g. "metric3d", "preload:000100.npy", "fallback(gradient)"
            """
            if self.mode == "metric3d":
                return self._get_metric3d(rgb_hwc)

            if self.mode == "preload":
                return self._get_preload(rgb_hwc, frame_idx, seq)

            # fallback
            return self._gradient_depth(rgb_hwc), "fallback(gradient)"

        @property
        def source_label(self) -> str:
            """Short one-word label for log headers."""
            return self.mode

        # ------------------------------------------------------------------
        # Metric3Dv2 backend
        # ------------------------------------------------------------------

        @staticmethod
        def _load_metric3d(ckpt_path: str | None, backbone: str):
            """Load Metric3Dv2 model.

            TODO: implement actual Metric3Dv2 loading.
            Expected interface after implementation:
                from mono.model.monodepth_model import get_configured_monodepth_model
                model = get_configured_monodepth_model(cfg, ...)
                model.load_state_dict(torch.load(ckpt_path)["model_state_dict"])
                model.eval().cuda()
                return model

            Reference: https://github.com/YvanYin/Metric3D
            """
            raise NotImplementedError(
                "Metric3Dv2 backend not yet connected.\n"
                "Steps to enable:\n"
                "  1. Clone https://github.com/YvanYin/Metric3D into the repo.\n"
                "  2. Install its requirements (mmcv, mmdet, timm …).\n"
                "  3. Replace this stub with the actual load call.\n"
                "  4. Update _get_metric3d() to call model.inference().\n"
                "Use --bev_depth_mode preload or fallback in the meantime."
            )

        def _get_metric3d(
            self, rgb_hwc: np.ndarray
        ) -> tuple[np.ndarray, str]:
            """Run Metric3Dv2 inference on one frame.

            TODO: replace stub body with actual inference call:
                input_tensor = preprocess(rgb_hwc)  # normalise, pad to 616×1064
                with torch.no_grad():
                    pred = self._model(input_tensor)
                depth = postprocess(pred, rgb_hwc.shape[:2])  # (H, W) float32 metres
                return depth, "metric3d"

            Reference preprocessing:
                mean = [123.675, 116.28, 103.53]
                std  = [58.395, 57.12, 57.375]
                canonical_size = (616, 1064)   # vit-small
            """
            raise NotImplementedError(
                "Metric3Dv2 inference not yet implemented. "
                "Use --bev_depth_mode preload or fallback."
            )

        # ------------------------------------------------------------------
        # Preload backend
        # ------------------------------------------------------------------

        def _get_preload(
            self, rgb_hwc: np.ndarray, frame_idx: int, seq: str
        ) -> tuple[np.ndarray, str]:
            """Load depth from a pre-computed .npy file.

            Expected filename convention:
                {depth_root}/{frame_idx:06d}.npy   → (H, W) float32 metres

            If the file is absent, falls back to gradient depth and records
            the missing path for the end-of-run summary.

            The .npy files can be produced offline by running Metric3Dv2 on
            the KITTI images and saving:
                np.save(f"{out_dir}/{idx:06d}.npy", depth_map.astype(np.float32))

            TODO: also support .png depth files (uint16, scale=256) as an
                  alternative format for compatibility with other tools.
            """
            if self.depth_root is None:
                self._missing_files.append(f"[no depth_root] frame={frame_idx}")
                return self._gradient_depth(rgb_hwc), "fallback(no_root)"

            npy_path = os.path.join(self.depth_root, f"{frame_idx:06d}.npy")
            if os.path.isfile(npy_path):
                depth = np.load(npy_path).astype(np.float32)
                # Sanity: must match image spatial shape
                H, W = rgb_hwc.shape[:2]
                if depth.shape != (H, W):
                    depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_LINEAR)
                return depth, f"preload:{os.path.basename(npy_path)}"

            # Try .png depth (uint16, metre = pixel / 256)
            png_path = os.path.join(self.depth_root, f"{frame_idx:06d}.png")
            if os.path.isfile(png_path):
                depth_u16 = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
                if depth_u16 is not None:
                    depth = (depth_u16.astype(np.float32) / 256.0)
                    H, W = rgb_hwc.shape[:2]
                    if depth.shape != (H, W):
                        depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
                    return depth, f"preload:{os.path.basename(png_path)}"

            self._missing_files.append(npy_path)
            return self._gradient_depth(rgb_hwc), "fallback(missing)"

        # ------------------------------------------------------------------
        # Fallback: gradient pseudo depth
        # ------------------------------------------------------------------

        @staticmethod
        def _gradient_depth(
            rgb_hwc: np.ndarray,
            min_depth: float = 3.0,
            max_depth: float = 50.0,
        ) -> np.ndarray:
            """Spatially-varying pseudo depth from image gradients + vertical bias.

            No model weights required.  Useful for quick debugging and as a
            fallback when precomputed depth is unavailable.

            Algorithm:
              1. Sobel edge magnitude M → high edge = nearer object
              2. Vertical weight V: 0 at top (sky/far), 1 at bottom (ground)
              3. depth = max - (max-min) * (0.5*M + 0.5*V)
              4. Gaussian blur to reduce patch noise

            TODO [Stage 5]: Remove once Metric3Dv2 is fully connected.
            """
            H, W = rgb_hwc.shape[:2]
            gray = cv2.cvtColor(rgb_hwc, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            edge = np.sqrt(sx ** 2 + sy ** 2)
            em = edge.max()
            if em > 1e-8:
                edge /= em
            v_w = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, np.newaxis]
            v_w = np.broadcast_to(v_w, (H, W)).copy()
            combined = 0.5 * edge + 0.5 * v_w
            depth = max_depth - (max_depth - min_depth) * combined
            depth = cv2.GaussianBlur(depth, (15, 15), sigmaX=5.0)
            return np.clip(depth, min_depth, max_depth).astype(np.float32)

        def missing_file_summary(self) -> str:
            """Return a summary of missing preload files (for logs)."""
            if not self._missing_files:
                return "  (all preload files found)"
            n = len(self._missing_files)
            sample = self._missing_files[:3]
            return f"  {n} missing preload file(s); first few:\n" + "\n".join(
                f"    {p}" for p in sample
            )

    def get_depth_provider(args) -> DepthProvider:
        """Construct and validate the DepthProvider from parsed CLI args.

        Raises ValueError for obviously wrong argument combinations.
        """
        mode = args.bev_depth_mode

        if mode == "preload" and args.bev_depth_root is None:
            print(
                "[BEV] WARNING: --bev_depth_mode preload but --bev_depth_root "
                "not set → will use fallback(gradient) for every frame.",
                color=FontColor.WARNING,
            )

        if mode == "metric3d" and args.metric3d_ckpt is None:
            raise ValueError(
                "--bev_depth_mode metric3d requires --metric3d_ckpt.\n"
                "Provide the path to the Metric3Dv2 checkpoint, or use "
                "--bev_depth_mode preload / fallback."
            )

        return DepthProvider(
            mode       = mode,
            depth_root = args.bev_depth_root,
            ckpt_path  = args.metric3d_ckpt,
            backbone   = args.metric3d_backbone,
        )

    def load_or_predict_metric_depth(
        provider: DepthProvider,
        rgb_hwc: np.ndarray,
        frame_idx: int,
        seq: str,
    ) -> tuple[np.ndarray, str]:
        """Single call-site for obtaining depth in the evaluation loop.

        Delegates to the appropriate DepthProvider backend.

        Parameters
        ----------
        provider  : DepthProvider instance built by get_depth_provider()
        rgb_hwc   : (H, W, 3) uint8 BGR
        frame_idx : 0-based index within the evaluated frame range
        seq       : sequence id string

        Returns
        -------
        depth_map    : (H, W) float32 metres, >0 valid
        source_label : string describing which backend was used
        """
        return provider.get_depth(rgb_hwc, frame_idx, seq)

    # ------------------------------------------------------------------
    # Patch feature helper (placeholder – RGB mean)
    # ------------------------------------------------------------------

    def make_placeholder_patch_feat(
        rgb_hwc: np.ndarray,
        patch_size: int = BEV_PATCH_SIZE,
    ) -> np.ndarray:
        """(Ph, Pw, 3) RGB patch-mean feature map.

        TODO: replace placeholder patch feature with DINOv2:
            patch_feat_map = dinov2_model.extract(rgb_hwc)  # (Ph, Pw, 384)
        """
        H, W = rgb_hwc.shape[:2]
        Ph = H // patch_size
        Pw = W // patch_size
        img_f = (
            rgb_hwc[: Ph * patch_size, : Pw * patch_size]
            .astype(np.float32) / 255.0
        )
        blocks = (
            img_f
            .reshape(Ph, patch_size, Pw, patch_size, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(Ph, Pw, patch_size * patch_size, 3)
        )
        return blocks.mean(axis=2).astype(np.float32)  # (Ph, Pw, 3)

    def rgb_tensor_to_hwc_uint8(rgb_tensor) -> np.ndarray:
        """Un-normalise (C,H,W) float tensor [−1,1] → (H,W,3) uint8."""
        if hasattr(rgb_tensor, "cpu"):
            arr = rgb_tensor.cpu().numpy()
        else:
            arr = np.asarray(rgb_tensor)
        if arr.ndim == 4:
            arr = arr[0]
        arr = np.clip(arr * 0.5 + 0.5, 0.0, 1.0)
        return (arr.transpose(1, 2, 0) * 255.0).astype(np.uint8)

    # ------------------------------------------------------------------
    # BEV compression / statistics helpers
    # ------------------------------------------------------------------

    def compress_bev_with_mode(
        bev: np.ndarray,
        hit_count: np.ndarray,
        mode: str,
    ) -> np.ndarray:
        """Compress (Bz,Bx,D) BEV to (Bz,Bx) float32 [0,1] using `mode`."""
        if mode == "feature_norm":
            norms = np.linalg.norm(bev, axis=-1)
            m = norms.max()
            return (norms / m).astype(np.float32) if m > 1e-8 else norms

        if mode == "occupancy":
            return (hit_count > 0).astype(np.float32)

        if mode == "density":
            dens = np.log1p(hit_count.astype(np.float32))
            m = dens.max()
            return (dens / m).astype(np.float32) if m > 1e-8 else dens

        raise ValueError(f"Unknown bev_reg_mode: {mode!r}")

    def bev_map_stats(compressed: np.ndarray) -> dict:
        valid = int((compressed > 0).sum())
        total = compressed.size
        return {
            "valid_cells": valid,
            "total_cells": total,
            "fill_ratio":  valid / max(total, 1),
            "max_val":     float(compressed.max()),
            "mean_val":    float(compressed[compressed > 0].mean())
                           if valid > 0 else 0.0,
        }

    def save_compressed_bev_png(compressed: np.ndarray, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        u8  = (np.clip(compressed, 0.0, 1.0) * 255).astype(np.uint8)
        vis = cv2.applyColorMap(u8, cv2.COLORMAP_VIRIDIS)
        cv2.imwrite(path, vis)

    # ------------------------------------------------------------------
    # Depth visualisation helpers
    # ------------------------------------------------------------------

    def save_depth_viz(
        depth_map: np.ndarray,
        patch_depth: np.ndarray,
        depth_dir: str,
        frame_idx: int,
    ) -> None:
        """Save raw depth + patch-median depth as coloured PNGs.

        Saved files
        -----------
        {depth_dir}/frame_depth_{frame_idx:06d}.png      – raw (H,W) depth map
        {depth_dir}/frame_patch_depth_{frame_idx:06d}.png – (Ph,Pw) patch medians

        Both use MAGMA colourmap (brighter = farther).
        """
        os.makedirs(depth_dir, exist_ok=True)

        def _to_magma_png(arr: np.ndarray) -> np.ndarray:
            """Normalise float array → MAGMA uint8 BGR image."""
            d_min = arr[arr > 0].min() if (arr > 0).any() else 0.0
            d_max = arr.max()
            if d_max - d_min < 1e-4:
                normed = np.zeros_like(arr, dtype=np.uint8)
            else:
                normed = ((arr - d_min) / (d_max - d_min) * 255).clip(0, 255).astype(np.uint8)
            return cv2.applyColorMap(normed, cv2.COLORMAP_MAGMA)

        raw_vis   = _to_magma_png(depth_map)
        patch_vis = _to_magma_png(patch_depth)

        cv2.imwrite(
            os.path.join(depth_dir, f"frame_depth_{frame_idx:06d}.png"),
            raw_vis,
        )
        # Upscale patch-depth to a viewable size for inspection
        ph, pw = patch_depth.shape
        scale  = max(1, BEV_PATCH_SIZE)
        patch_big = cv2.resize(
            patch_vis, (pw * scale, ph * scale), interpolation=cv2.INTER_NEAREST
        )
        cv2.imwrite(
            os.path.join(depth_dir, f"frame_patch_depth_{frame_idx:06d}.png"),
            patch_big,
        )

    # ------------------------------------------------------------------
    # Frame BEV construction
    # ------------------------------------------------------------------

    def build_frame_bev_with_counts(
        rgb_tensor,
        K_np: np.ndarray,
        T_w_c: np.ndarray,
        depth_map: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build frame BEV feature map, hit counts, and patch-depth map.

        Parameters
        ----------
        depth_map : (H, W) float32 metres – from DepthProvider

        Returns
        -------
        frame_bev   : (Bz, Bx, D) float32
        hit_count   : (Bz, Bx)    int32
        patch_depth : (Ph, Pw)    float32  – for depth visualisation
        """
        # ---- patch features (RGB mean placeholder) -------------------
        # TODO: replace placeholder patch feature with DINOv2
        rgb_hwc       = rgb_tensor_to_hwc_uint8(rgb_tensor)
        patch_feat_map = make_placeholder_patch_feat(rgb_hwc, BEV_PATCH_SIZE)

        # ---- depth → patches → 3D lift --------------------------------
        patch_depth = bev_sys.build_patch_median_depth(depth_map, BEV_PATCH_SIZE)
        points_cam, valid_indices = bev_sys.lift_patch_centers_to_3d(
            patch_depth, K_np.astype(np.float64), BEV_PATCH_SIZE
        )

        if points_cam.shape[0] == 0:
            D = patch_feat_map.shape[2]
            return (
                np.zeros((BEV_BZ, BEV_BX, D), dtype=np.float32),
                np.zeros((BEV_BZ, BEV_BX),    dtype=np.int32),
                patch_depth,
            )

        points_world = bev_sys.transform_points(T_w_c, points_cam)
        valid_feats  = bev_sys.gather_valid_patch_features(patch_feat_map, valid_indices)

        frame_bev, hit_count = bev_sys.splat_to_bev_with_counts(
            points_world, valid_feats,
            bev_res=BEV_RES,
            x_range=BEV_X_RANGE,
            z_range=BEV_Z_RANGE,
        )
        return frame_bev, hit_count, patch_depth

    # ------------------------------------------------------------------
    # Submap aggregation
    # ------------------------------------------------------------------

    def aggregate_submap(
        frame_bevs:   list[np.ndarray],
        frame_counts: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        submap_bev   = np.zeros_like(frame_bevs[0])
        submap_count = np.zeros_like(frame_counts[0])
        for bev, cnt in zip(frame_bevs, frame_counts):
            submap_bev   = np.maximum(submap_bev, bev)
            submap_count = submap_count + cnt
        return submap_bev, submap_count

    # ------------------------------------------------------------------
    # Registration helpers
    # ------------------------------------------------------------------

    def get_T_w_c_for_frame(idx: int, gt_poses_so_far: list) -> np.ndarray:
        """Return GT pose as world-from-camera proxy.

        TODO: Replace with ViSTA's online estimated pose mid-loop.
        """
        return gt_poses_so_far[idx].astype(np.float64)

    def is_boundary_solution(dx: float, dz: float, dyaw: float) -> bool:
        dyaw_deg = math.degrees(dyaw)
        at_x   = abs(abs(dx)      - BOUNDARY_X_M)    < BEV_RES * 1.5
        at_z   = abs(abs(dz)      - BOUNDARY_Z_M)    < BEV_RES * 1.5
        at_yaw = abs(abs(dyaw_deg) - args.yaw_max)   < args.yaw_step * 0.6
        return at_x or at_z or at_yaw

    def save_reg_debug_pngs(
        compressed_a: np.ndarray,
        compressed_b: np.ndarray,
        dyaw:         float,
        reg_debug_dir: str,
        label_a:      str,
        label_b:      str,
    ) -> None:
        os.makedirs(reg_debug_dir, exist_ok=True)
        save_compressed_bev_png(compressed_a,
            os.path.join(reg_debug_dir, f"submap_{label_a}_A.png"))
        save_compressed_bev_png(compressed_b,
            os.path.join(reg_debug_dir, f"submap_{label_b}_B.png"))
        H, W   = compressed_b.shape
        cx, cy = W / 2.0, H / 2.0
        M = cv2.getRotationMatrix2D((cx, cy), -math.degrees(dyaw), 1.0)
        b_rot = cv2.warpAffine(compressed_b, M, (W, H),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        save_compressed_bev_png(b_rot,
            os.path.join(reg_debug_dir, f"submap_{label_b}_B_rot.png"))

    def write_registration_line(
        fp, label_a: str, label_b: str,
        dx: float, dz: float, dyaw: float, conf: float,
        stats_a: dict, stats_b: dict,
        mode: str, boundary: bool,
        depth_source: str,
    ) -> None:
        dyaw_deg = math.degrees(dyaw)
        line = (
            f"{label_a} vs {label_b} | "
            f"mode={mode}  depth={depth_source}  "
            f"dx={dx:+.4f}m  dz={dz:+.4f}m  "
            f"dyaw={dyaw_deg:+.3f}deg  conf={conf:.5f}  "
            f"cellsA={stats_a['valid_cells']}({stats_a['fill_ratio']:.2%})  "
            f"cellsB={stats_b['valid_cells']}({stats_b['fill_ratio']:.2%})  "
            f"maxA={stats_a['max_val']:.3f}  meanA={stats_a['mean_val']:.3f}  "
            f"maxB={stats_b['max_val']:.3f}  meanB={stats_b['mean_val']:.3f}"
        )
        warnings = []
        if conf < CONF_WARN:
            warnings.append(f"LOW_CONF(<{CONF_WARN})")
        if stats_a["valid_cells"] == 0:
            warnings.append("EMPTY_A")
        if stats_b["valid_cells"] == 0:
            warnings.append("EMPTY_B")
        if boundary:
            warnings.append("BOUNDARY_SOLUTION")
        if warnings:
            line += "  [WARN: " + " ".join(warnings) + "]"
        fp.write(line + "\n")

    # ------------------------------------------------------------------
    # Trajectory helpers (unchanged)
    # ------------------------------------------------------------------

    def poses_to_xyz(poses):
        poses = np.asarray(poses)
        if poses.ndim == 3 and poses.shape[1:] == (4, 4):
            return poses[:, :3, 3]
        raise ValueError(f"Expected (N,4,4), got {poses.shape}")

    def maybe_invert_pose_list(poses, invert=False):
        if not invert:
            return poses
        return [np.linalg.inv(p) for p in poses]

    def save_traj_plane_plot(est_xyz, gt_xyz, plane, save_path, title=None):
        axis_map = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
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
        ax  = fig.add_subplot(111, projection="3d")
        ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], gt_xyz[:, 2], "--",
                label="reference", color="gray")
        ax.plot(est_xyz[:, 0], est_xyz[:, 1], est_xyz[:, 2], label="estimate")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel("z (m)")
        ax.set_title(title or "3D trajectory")
        ax.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    def save_all_traj_plots(raw_est_poses, gt_poses,
                            traj_est_aligned, traj_ref_aligned,
                            out_dir, prefix="traj"):
        os.makedirs(out_dir, exist_ok=True)
        raw_est_xyz     = poses_to_xyz(np.asarray(raw_est_poses))
        raw_gt_xyz      = poses_to_xyz(np.asarray(gt_poses))
        aligned_est_xyz = traj_est_aligned.positions_xyz
        aligned_gt_xyz  = traj_ref_aligned.positions_xyz
        for plane in ["xy", "xz", "yz"]:
            save_traj_plane_plot(raw_est_xyz, raw_gt_xyz, plane=plane,
                save_path=os.path.join(out_dir, f"{prefix}_raw_{plane}.png"),
                title=f"Raw trajectory on {plane.upper()} plane")
            save_traj_plane_plot(aligned_est_xyz, aligned_gt_xyz, plane=plane,
                save_path=os.path.join(out_dir, f"{prefix}_aligned_{plane}.png"),
                title=f"Aligned trajectory on {plane.upper()} plane")
        save_traj_3d_plot(raw_est_xyz, raw_gt_xyz,
            save_path=os.path.join(out_dir, f"{prefix}_raw_3d.png"),
            title="Raw 3D trajectory")
        save_traj_3d_plot(aligned_est_xyz, aligned_gt_xyz,
            save_path=os.path.join(out_dir, f"{prefix}_aligned_3d.png"),
            title="Aligned 3D trajectory")

    # ==================================================================
    # Main evaluation loop
    # ==================================================================

    dataset_name  = "kitti"
    output_folder = cfg.output_dir
    os.makedirs(output_folder, exist_ok=True)

    sequences_dir = os.path.join(cfg.dataset_folder, "sequences")
    poses_dir     = os.path.join(cfg.dataset_folder, "poses")
    if not os.path.isdir(sequences_dir):
        raise FileNotFoundError(f"Expected sequences folder: {sequences_dir}")

    # Initialise depth provider once (model load is expensive)
    depth_provider = get_depth_provider(args)

    traj_errors = []
    kitti_trans = []
    kitti_rot   = []
    seq_done    = []

    for seq in args.sequences:
        seq_path = os.path.join(sequences_dir, seq)
        if not os.path.isdir(seq_path):
            print(f"[Skip] sequence {seq} not found at {seq_path}",
                  color=FontColor.WARNING)
            continue

        pose_file = os.path.join(poses_dir, f"{seq}.txt")
        if not os.path.isfile(pose_file):
            print(f"[Skip] no GT poses for {seq} (missing {pose_file})",
                  color=FontColor.WARNING)
            continue

        dataset = SLAM_KITTI(
            seq_path, resolution=None, camera=args.camera,
            invert_pose_gt=False, keep_first_frame_identity=True,
            keep_aspect_resize_long_side=1216, use_crop_resize_helper=False,
        )

        slam = OnlineSLAM(
            ckpt_path=cfg.STA_pretrain_path, vocab_path=cfg.vocab_path,
            verbose=cfg.verbose, max_view_num=cfg.max_view_num,
            neighbor_edge_num=cfg.neighbor_edge_num,
            loop_edge_num=cfg.loop_edge_num,
            loop_dist_min=cfg.loop_dist_min, loop_nms=cfg.loop_nms,
            loop_cand_thresh_neighbor=cfg.loop_cand_thresh_neighbor,
            conf_thres=cfg.point_conf_thres, rel_pose_thres=cfg.rel_pose_thres,
            flow_thres=cfg.flow_thres, pgo_every=cfg.pgo_every,
        )

        last   = min(len(dataset), args.first_n)
        inputs = list(range(0, last, 1))

        out_prefix    = f"{output_folder}/{dataset_name}_{seq}"
        bev_dir       = os.path.join(out_prefix, "bev")
        reg_debug_dir = os.path.join(bev_dir, "reg_debug")
        depth_dir     = os.path.join(bev_dir, "depth")
        for d in [bev_dir, reg_debug_dir, depth_dir]:
            os.makedirs(d, exist_ok=True)

        reg_log_path = os.path.join(bev_dir, "registration_results.txt")
        reg_log_fp   = open(reg_log_path, "w")
        reg_log_fp.write(
            f"# BEV SE(2) registration log  –  sequence {seq}\n"
            f"# depth_source={depth_provider.source_label}  bev_reg_mode={REG_MODE}\n"
            f"# bev_res={BEV_RES} m  submap_len={SUBMAP_LEN}\n"
            f"# x_range={BEV_X_RANGE}  z_range={BEV_Z_RANGE}\n"
            f"# yaw_search=[{args.yaw_min},{args.yaw_max}] step={args.yaw_step} deg\n"
            f"# TODO: replace placeholder patch feature with DINOv2\n"
            f"# TODO: move DepthProvider into separate reusable module\n"
            f"# TODO: integrate BEV factor into OnlineSLAM graph\n"
            f"#\n"
        )

        gt_poses  = []
        gt_depth  = []
        K_current = None

        cur_bevs:   list[np.ndarray] = []
        cur_counts: list[np.ndarray] = []
        cur_start:  int              = 0
        prev_compressed: np.ndarray | None = None
        prev_label:      str               = ""
        last_depth_source: str             = depth_provider.source_label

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

            # ---- standard SLAM step (unchanged) ----------------------
            img_gray  = (data.gray.squeeze(0).numpy() * 255).astype(np.uint8)
            img_shape = torch.tensor(data.rgb.shape[1:3]).unsqueeze(0)
            img       = data.rgb.unsqueeze(0).to(slam.device)
            slam.step(
                {"rgb": img, "shape": img_shape,
                 "gray": img_gray, "view_name": data.img_name},
                force_pgo=(idx == len(inputs) - 1),
            )

            gt_depth.append(data.depth)
            K_current = data.intrinsic
            gt_poses.append(data.camera_pose)

            # ---- depth retrieval (Stage 5 swap point) ----------------
            rgb_hwc = rgb_tensor_to_hwc_uint8(data.rgb)
            depth_map, depth_src = load_or_predict_metric_depth(
                depth_provider, rgb_hwc, idx, seq
            )
            last_depth_source = depth_src

            # ---- BEV construction ------------------------------------
            T_w_c = get_T_w_c_for_frame(idx, gt_poses)
            frame_bev, hit_count, patch_depth = build_frame_bev_with_counts(
                data.rgb, K_current, T_w_c, depth_map
            )
            cur_bevs.append(frame_bev)
            cur_counts.append(hit_count)

            # ---- Save frame BEV (sparse) -----------------------------
            if idx % BEV_SAVE_EVERY == 0:
                compressed_frame = compress_bev_with_mode(
                    frame_bev, hit_count, REG_MODE
                )
                save_compressed_bev_png(
                    compressed_frame,
                    os.path.join(bev_dir, f"frame_bev_{idx:06d}.png"),
                )

            # ---- Save depth visualisations (sparse) ------------------
            if idx % DEPTH_SAVE_EVERY == 0:
                save_depth_viz(depth_map, patch_depth, depth_dir, idx)

            # ---- Submap finalisation ---------------------------------
            if len(cur_bevs) >= SUBMAP_LEN or (idx == len(inputs) - 1):
                submap_end   = idx
                submap_label = f"{cur_start:06d}_{submap_end:06d}"

                submap_bev, submap_count = aggregate_submap(cur_bevs, cur_counts)
                compressed_cur = compress_bev_with_mode(
                    submap_bev, submap_count, REG_MODE
                )
                stats_cur = bev_map_stats(compressed_cur)

                save_compressed_bev_png(
                    compressed_cur,
                    os.path.join(bev_dir, f"submap_bev_{submap_label}.png"),
                )

                if prev_compressed is not None:
                    stats_prev = bev_map_stats(prev_compressed)

                    dx, dz, dyaw, conf = bev_sys.register_bev_se2(
                        bev_A=prev_compressed,
                        bev_B=compressed_cur,
                        yaw_min_deg=args.yaw_min,
                        yaw_max_deg=args.yaw_max,
                        yaw_step_deg=args.yaw_step,
                        bev_res=BEV_RES,
                    )

                    boundary = is_boundary_solution(dx, dz, dyaw)

                    write_registration_line(
                        reg_log_fp,
                        label_a=prev_label, label_b=submap_label,
                        dx=dx, dz=dz, dyaw=dyaw, conf=conf,
                        stats_a=stats_prev, stats_b=stats_cur,
                        mode=REG_MODE, boundary=boundary,
                        depth_source=last_depth_source,
                    )
                    reg_log_fp.flush()

                    save_reg_debug_pngs(
                        compressed_a=prev_compressed,
                        compressed_b=compressed_cur,
                        dyaw=dyaw,
                        reg_debug_dir=reg_debug_dir,
                        label_a=prev_label, label_b=submap_label,
                    )

                    # TODO: integrate BEV factor into OnlineSLAM graph
                    # bev_factor = build_se2_factor(dx, dz, dyaw, conf,
                    #     frame_a=prev_label, frame_b=submap_label)
                    # slam.pose_graph.add_bev_factor(bev_factor)

                prev_compressed = compressed_cur
                prev_label      = submap_label
                cur_bevs        = []
                cur_counts      = []
                cur_start       = idx + 1

        reg_log_fp.close()
        pbar.close()
        torch.cuda.empty_cache()

        # Log preload missing files summary
        if depth_provider.mode == "preload" and depth_provider._missing_files:
            print(
                f"[BEV] preload depth missing file summary:\n"
                + depth_provider.missing_file_summary(),
                color=FontColor.WARNING,
            )

        # ------------------------------------------------------------------
        # Trajectory evaluation (unchanged)
        # ------------------------------------------------------------------

        est_poses_raw = []
        for i in range(slam.view_num):
            view = slam.get_view(i, return_pose=True, return_depth=False,
                                 return_intri=False)
            est_poses_raw.append(view.pose.cpu().numpy())

        est_poses = maybe_invert_pose_list(est_poses_raw, invert=args.invert_est_pose)

        slam.save_data_all(
            out_prefix, save_view_graph=True, traj_name_postfix=None,
            save_poses=True, save_images=True, save_depths=True,
            save_intrinsics=True, save_confs=True, save_ply=True,
            gt_poses=gt_poses, gt_depths=gt_depth, gt_intrinsics=K_current,
        )

        print("Evaluating trajectory (APE + KITTI metrics) ...",
              color=FontColor.EVAL)
        traj_est_aligned, traj_ref_aligned, r_a, t_a, s, ape_statistics = \
            full_traj_eval(est_poses, gt_poses, out_prefix, "traj")

        plot_prefix = "traj_inv_est" if args.invert_est_pose else "traj"
        save_all_traj_plots(
            raw_est_poses=est_poses, gt_poses=gt_poses,
            traj_est_aligned=traj_est_aligned, traj_ref_aligned=traj_ref_aligned,
            out_dir=out_prefix, prefix=plot_prefix,
        )

        print(f"BEV outputs → {bev_dir}", color=FontColor.EVAL)
        print(f"  depth viz  → {depth_dir}", color=FontColor.EVAL)
        print(f"  reg log    → {reg_log_path}", color=FontColor.EVAL)
        print(f"  reg debug  → {reg_debug_dir}", color=FontColor.EVAL)

        traj_errors.append(ape_statistics["rmse"])
        seq_done.append(seq)

        kitti_stats = kitti_odometry_metrics_from_aligned(
            traj_est_aligned, traj_ref_aligned
        )
        kitti_trans.append(kitti_stats["trans_error_percent"])
        kitti_rot.append(kitti_stats["rot_error_deg_per_m"])

        output_str  = "#" * 35 + f"\nEvaluation KITTI sequence {seq}\n"
        output_str += "#" * 10 + " (1) APE " + "#" * 10 + "\n"
        output_str += f"  frames evaluated: {len(inputs)}\n"
        output_str += f"  RMSE [m]: {ape_statistics['rmse']}\n"
        output_str += f"  APE statistics: {ape_statistics}\n"
        output_str += "#" * 10 + " (2) KITTI official metrics " + "#" * 10 + "\n"
        output_str += f"  translation error [%]: {kitti_stats['trans_error_percent']:.4f}\n"
        output_str += f"  rotation error [deg/m]: {kitti_stats['rot_error_deg_per_m']:.6f}\n"
        output_str += "#" * 10 + " (3) BEV debug " + "#" * 10 + "\n"
        output_str += f"  depth_source : {depth_provider.source_label}\n"
        output_str += f"  bev_reg_mode : {REG_MODE}\n"
        output_str += f"  bev_res      : {BEV_RES} m\n"
        output_str += f"  submap_len   : {SUBMAP_LEN} frames\n"
        output_str += f"  x_range      : {BEV_X_RANGE}\n"
        output_str += f"  z_range      : {BEV_Z_RANGE}\n"
        output_str += f"  depth dir    : {depth_dir}\n"
        output_str += f"  reg log      : {reg_log_path}\n"
        output_str += f"  reg debug    : {reg_debug_dir}\n"
        if depth_provider.mode == "preload" and depth_provider._missing_files:
            output_str += depth_provider.missing_file_summary() + "\n"
        output_str += "#" * 35 + "\n"

        with open(f"{out_prefix}/evaluation_results.txt", "w") as fp:
            fp.write(output_str)

        print(output_str, color=FontColor.EVAL)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    for i, seq in enumerate(seq_done):
        print(
            f"{seq}: APE RMSE = {traj_errors[i]:.6f} m  |  "
            f"KITTI trans = {kitti_trans[i]:.4f} %  |  "
            f"KITTI rot = {kitti_rot[i]:.6f} deg/m",
            color=FontColor.EVAL,
        )

    if traj_errors:
        avg_rmse  = sum(traj_errors) / len(traj_errors)
        avg_trans = sum(kitti_trans)  / len(kitti_trans)
        avg_rot   = sum(kitti_rot)    / len(kitti_rot)
        print("Average:", color=FontColor.EVAL)
        print(f"  APE RMSE (m): {avg_rmse}", color=FontColor.EVAL)
        print(f"  KITTI trans (%): {avg_trans}  |  KITTI rot (deg/m): {avg_rot}",
              color=FontColor.EVAL)
        with open(os.path.join(output_folder, "avg_traj_rmse.txt"), "w") as f:
            f.write(f"APE_RMSE_m: {avg_rmse}\n")
            f.write(f"KITTI_trans_percent: {avg_trans}\n")
            f.write(f"KITTI_rot_deg_per_m: {avg_rot}\n")

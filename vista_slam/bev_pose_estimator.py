import math
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
import torch
import pypose as pp


class BEVPoseEstimator:
    """
    DINOv2/Depth 기반 BEV 상대자세 추정기.

    핵심 아이디어:
    1) 두 이미지에서 depth를 얻어 point cloud를 만든다.
    2) point cloud를 XY 평면으로 내려 BEV grid를 만든다.
    3) BEV feature 유사도(cosine)로 대응점을 고른다.
    4) 대응 3D 점쌍으로 Umeyama 정합을 수행해 Sim3를 얻는다.

    주의:
    - ViSTA-SLAM의 intrinsics-free 특성을 유지하기 위해 실제 카메라 intrinsics 대신
      canonical intrinsics를 사용한다.
    - 본 클래스는 pose graph optimizer를 변경하지 않으며, 결과 Sim3만 edge로 제공한다.
    """

    def __init__(
        self,
        bev_resolution: float = 0.1,
        topk_matches: int = 128,
        device: Optional[torch.device] = None,
        depth_predictor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        dino_feature_extractor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        min_depth: float = 1e-3,
        max_depth: float = 80.0,
        spatial_gate_max: float = 5.0,
        match_topk_per_cell: int = 3,
        ransac_iters: int = 200,
        ransac_sample_size: int = 4,
        ransac_inlier_thresh: float = 0.25,
    ):
        """
        Args:
            bev_resolution: BEV grid 해상도(m/cell)
            topk_matches: BEV 매칭에서 사용할 최대 대응 개수
            device: torch 연산 장치
            depth_predictor: 외부 depth 모델 함수
              - 입력: RGB 이미지(np.uint8, HxWx3)
              - 출력: depth(np.float32, HxW, metric depth 권장)
            dino_feature_extractor: 외부 DINOv2 특징 추출 함수
              - 입력: RGB 이미지(np.uint8, HxWx3)
              - 출력: feature map(np.float32, HxWxC)
            min_depth/max_depth: depth 유효 범위
        """
        self.bev_resolution = bev_resolution
        self.topk_matches = topk_matches
        self.device = device if device is not None else torch.device("cpu")
        self.depth_predictor = depth_predictor
        self.dino_feature_extractor = dino_feature_extractor
        # 외부 요청 포맷과 호환되는 별칭
        self.feature_model = dino_feature_extractor
        self.feature_extractor = dino_feature_extractor
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.spatial_gate_max = spatial_gate_max
        self.match_topk_per_cell = match_topk_per_cell
        self.ransac_iters = ransac_iters
        self.ransac_sample_size = ransac_sample_size
        self.ransac_inlier_thresh = ransac_inlier_thresh
        # 마지막 추정의 디버깅 정보를 보관한다.
        self.last_debug = {}
        print("[BEV] estimator initialized")
        print("[BEV] depth predictor:", type(self.depth_predictor))
        print("[BEV] feature extractor:", type(self.feature_extractor))
        if self.depth_predictor is None:
            print("[WARN] depth predictor is None")
        if self.feature_extractor is None:
            print("[WARN] feature extractor is None")

    def regress_bev_two_views(self, image_i, image_j) -> Tuple[torch.Tensor, float]:
        """
        테스트/디버깅 편의를 위한 공개 API.
        - 반환 형식을 직관적으로 쓰기 위해 Sim3를 4x4 행렬로 변환해 반환한다.
        - 내부적으로는 estimate()를 호출한다.
        """
        print("[DEBUG] depth predictor:", type(self.depth_predictor))
        print("[DEBUG] feature extractor:", type(self.feature_model))
        sim3, quality = self.estimate(image_i, image_j)
        dbg = self.last_debug
        depth_i_stats = dbg.get("depth_i_stats")
        if depth_i_stats is not None:
            print("[DEBUG] depth stats:", depth_i_stats[0], depth_i_stats[1], depth_i_stats[2])
        else:
            print("[DEBUG] depth stats:", "N/A")
        feat_diff_stats = dbg.get("feat_diff_stats")
        if feat_diff_stats is not None:
            print("[DEBUG] ||feat_i-feat_j|| stats:", feat_diff_stats[0], feat_diff_stats[1], feat_diff_stats[2])
        depth_diff_stats = dbg.get("depth_diff_stats")
        if depth_diff_stats is not None:
            print("[DEBUG] |depth_i-depth_j| stats:", depth_diff_stats[0], depth_diff_stats[1], depth_diff_stats[2])
        depth_hist_bins = dbg.get("depth_diff_hist_bins")
        depth_hist_counts = dbg.get("depth_diff_hist_counts")
        if depth_hist_bins is not None and depth_hist_counts is not None:
            print("[DEBUG] depth diff histogram bins:", depth_hist_bins)
            print("[DEBUG] depth diff histogram counts:", depth_hist_counts)
        feat_i_shape = dbg.get("feat_i_shape", "N/A")
        print("[DEBUG] feature shape:", feat_i_shape)
        bev_i_shape = dbg.get("bev_i_shape", "N/A")
        print("[DEBUG] bev_i shape:", bev_i_shape)
        matches_i = dbg.get("matches_i", np.zeros((0, 3), dtype=np.float32))
        matches_j = dbg.get("matches_j", np.zeros((0, 3), dtype=np.float32))
        print("[DEBUG] first 5 matches:", matches_i[:5], matches_j[:5])
        pts_i_shape = dbg.get("registration_points_shape", "N/A")
        print("[DEBUG] num points for registration:", pts_i_shape)
        sim3_mat = sim3.matrix().squeeze(0)
        return sim3_mat, quality

    def estimate(self, image_i, image_j) -> Tuple[pp.LieTensor, float]:
        """
        두 이미지로부터 Sim3(j->i)와 quality score를 계산한다.

        반환 방향:
        - ViSTA-SLAM의 STA edge 포맷과 동일하게 j->i 방향 Sim3를 반환한다.
        """
        rgb_i = self._to_numpy_rgb(image_i)
        rgb_j = self._to_numpy_rgb(image_j)

        depth_i = self._estimate_depth(rgb_i)
        depth_j = self._estimate_depth(rgb_j)

        pts_i, feat_i = self._image_to_point_feature(rgb_i, depth_i)
        pts_j, feat_j = self._image_to_point_feature(rgb_j, depth_j)

        # 프레임 간 feature/depth 다양성 진단
        min_feat_n = min(feat_i.shape[0], feat_j.shape[0])
        if min_feat_n > 0:
            feat_diff = np.linalg.norm(feat_i[:min_feat_n] - feat_j[:min_feat_n], axis=1)
            feat_diff_stats = (
                float(feat_diff.min()),
                float(feat_diff.max()),
                float(feat_diff.mean()),
            )
        else:
            feat_diff_stats = (0.0, 0.0, 0.0)
        depth_abs_diff = np.abs(depth_i - depth_j)
        depth_diff_stats = (
            float(depth_abs_diff.min()),
            float(depth_abs_diff.max()),
            float(depth_abs_diff.mean()),
        )
        depth_hist_bins = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
        depth_hist_counts = np.histogram(depth_abs_diff.reshape(-1), bins=np.array(depth_hist_bins, dtype=np.float32))[0].tolist()

        bev_feat_i, bev_xyz_i = self._build_bev_grid(pts_i, feat_i)
        bev_feat_j, bev_xyz_j = self._build_bev_grid(pts_j, feat_j)

        src_pts, dst_pts = self._match_bev_cells(bev_feat_i, bev_xyz_i, bev_feat_j, bev_xyz_j)
        self.last_debug = {
            "depth_i_stats": (
                float(depth_i.min()),
                float(depth_i.max()),
                float(depth_i.mean()),
            ),
            "depth_j_stats": (
                float(depth_j.min()),
                float(depth_j.max()),
                float(depth_j.mean()),
            ),
            "feat_i_shape": tuple(feat_i.shape),
            "feat_j_shape": tuple(feat_j.shape),
            "bev_i_shape": tuple(bev_feat_i.shape),
            "bev_j_shape": tuple(bev_feat_j.shape),
            "num_bev_cells_i": int(bev_feat_i.shape[0]),
            "num_bev_cells_j": int(bev_feat_j.shape[0]),
            "num_matched_cells": int(src_pts.shape[0]),
            "matches_i": src_pts,
            "matches_j": dst_pts,
            "registration_points_shape": tuple(src_pts.shape),
            "registration_residual": float("inf"),
            "inlier_ratio": 0.0,
            "quality": 0.0,
            "feat_diff_stats": feat_diff_stats,
            "depth_diff_stats": depth_diff_stats,
            "depth_diff_hist_bins": depth_hist_bins,
            "depth_diff_hist_counts": depth_hist_counts,
            "bev_feat_i": bev_feat_i,
            "bev_feat_j": bev_feat_j,
            "bev_xyz_i": bev_xyz_i,
            "bev_xyz_j": bev_xyz_j,
        }
        if src_pts.shape[0] < 6:
            # 대응점이 너무 적으면 신뢰할 수 없으므로 단위 Sim3 + 낮은 quality 반환
            return pp.identity_Sim3(1).to(self.device), 0.0

        sim3_i_to_j, residual, inlier_ratio = self._ransac_sim3(src_pts, dst_pts)
        # ViSTA-SLAM edge 방향(j->i)에 맞추기 위해 역변환 사용
        sim3_j_to_i = sim3_i_to_j.Inv()
        quality = self._compute_quality(inlier_ratio, residual)
        self.last_debug["registration_residual"] = float(residual)
        self.last_debug["inlier_ratio"] = float(inlier_ratio)
        self.last_debug["quality"] = float(quality)
        return sim3_j_to_i, quality

    def _to_numpy_rgb(self, image) -> np.ndarray:
        """
        입력 이미지를 uint8 RGB(H, W, 3)로 통일한다.
        - torch tensor(C,H,W) [-1,1] / [0,1] 모두 처리
        - numpy(H,W,3)도 처리
        """
        if isinstance(image, torch.Tensor):
            img = image.detach().cpu()
            if img.ndim == 3 and img.shape[0] in (1, 3):
                img = img.permute(1, 2, 0).numpy()
            else:
                img = img.numpy()
        else:
            img = np.asarray(image)

        if img.dtype != np.float32:
            img = img.astype(np.float32)

        # [-1,1] 범위였던 ViSTA 입력을 [0,1]로 변환
        if img.min() < 0.0:
            img = (img + 1.0) / 2.0
        img = np.clip(img, 0.0, 1.0)
        return (img * 255.0).astype(np.uint8)

    def _estimate_depth(self, rgb: np.ndarray) -> np.ndarray:
        """
        depth 추정.
        - depth_predictor가 있으면(예: DepthAnythingV3/Metric3D wrapper) 우선 사용
        - 없으면 안전한 fallback depth를 사용해 파이프라인 자체가 깨지지 않게 한다.
        """
        if self.depth_predictor is not None:
            depth = self.depth_predictor(rgb)
            depth = np.asarray(depth, dtype=np.float32)
        else:
            print("[WARNING] using fallback depth")
            # fallback: 실제 metric depth 대체가 아니라 실행 안전성용 기본값
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            depth = 1.0 + 4.0 * cv2.GaussianBlur(gray, (0, 0), 1.0)

        depth = np.clip(depth, self.min_depth, self.max_depth)
        return depth

    def _canonical_intrinsics(self, h: int, w: int):
        """
        intrinsics-free 조건을 유지하기 위한 canonical intrinsics.
        fx = fy = w, cx = w/2, cy = h/2
        """
        fx = float(w)
        fy = float(w)
        cx = float(w) * 0.5
        cy = float(h) * 0.5
        return fx, fy, cx, cy

    def _image_to_point_feature(self, rgb: np.ndarray, depth: np.ndarray):
        """
        RGB + depth를 3D 점들과 점 특징으로 변환한다.
        - 3D 점: canonical intrinsics 기반 pseudo backprojection
        - 점 특징:
          1) DINOv2 feature가 있으면 DINO feature 사용
          2) 없으면 색상+좌표+depth 기반 fallback feature 사용
        """
        h, w = depth.shape
        fx, fy, cx, cy = self._canonical_intrinsics(h, w)

        v, u = np.indices((h, w), dtype=np.float32)
        z = depth
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        pts = np.stack([x, y, z], axis=-1).reshape(-1, 3)

        rgb_f = rgb.astype(np.float32) / 255.0
        uv_norm = np.stack([u / max(w - 1, 1), v / max(h - 1, 1)], axis=-1)
        z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
        dino_feat = self._extract_dino_feature(rgb)
        if dino_feat is not None:
            feat = np.concatenate([dino_feat, z_norm[..., None]], axis=-1).reshape(-1, dino_feat.shape[-1] + 1)
        else:
            feat = np.concatenate([rgb_f, uv_norm, z_norm[..., None]], axis=-1).reshape(-1, 6)

        valid = np.isfinite(pts).all(axis=1) & (pts[:, 2] > self.min_depth)
        return pts[valid], feat[valid]

    def _extract_dino_feature(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        """
        DINOv2 특징 추출.
        - 외부에서 dino_feature_extractor를 주입하면 해당 출력을 사용
        - 미주입 시 None을 반환하여 fallback feature 경로로 진행
        """
        if self.feature_model is None:
            print("[WARNING] using fallback feature extractor")
            return None
        feat = self.feature_model(rgb)
        feat = np.asarray(feat, dtype=np.float32)
        if feat.ndim != 3:
            print("[WARNING] using fallback feature extractor")
            return None
        if feat.shape[:2] != rgb.shape[:2]:
            feat = cv2.resize(feat, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            if feat.ndim == 2:
                feat = feat[..., None]
        return feat

    def _build_bev_grid(self, pts: np.ndarray, feat: np.ndarray):
        """
        point cloud를 XY 평면으로 투영하여 BEV grid를 만든다.
        각 셀은 mean pooling된 feature와 xyz centroid를 가진다.
        """
        if pts.shape[0] == 0:
            return np.zeros((0, feat.shape[1]), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        xy = pts[:, :2]
        cell_xy = np.floor(xy / self.bev_resolution).astype(np.int32)
        keys, inv = np.unique(cell_xy, axis=0, return_inverse=True)

        num_cells = keys.shape[0]
        feat_dim = feat.shape[1]
        feat_sum = np.zeros((num_cells, feat_dim), dtype=np.float64)
        xyz_sum = np.zeros((num_cells, 3), dtype=np.float64)
        cnt = np.zeros((num_cells, 1), dtype=np.float64)

        np.add.at(feat_sum, inv, feat)
        np.add.at(xyz_sum, inv, pts)
        np.add.at(cnt, inv, 1.0)

        bev_feat = (feat_sum / np.maximum(cnt, 1e-6)).astype(np.float32)
        bev_xyz = (xyz_sum / np.maximum(cnt, 1e-6)).astype(np.float32)
        return bev_feat, bev_xyz

    def _match_bev_cells(self, feat_i, xyz_i, feat_j, xyz_j):
        """
        BEV feature cosine similarity 기반 top-k 대응을 고른다.
        대응점은 각 셀의 3D centroid를 사용한다.
        """
        if feat_i.shape[0] == 0 or feat_j.shape[0] == 0:
            print("[DEBUG] match logic executed")
            print("[DEBUG] similarity matrix shape:", (feat_i.shape[0], feat_j.shape[0]))
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        fi = torch.from_numpy(feat_i).float().to(self.device)
        fj = torch.from_numpy(feat_j).float().to(self.device)
        fi = fi / (torch.linalg.norm(fi, dim=1, keepdim=True) + 1e-6)
        fj = fj / (torch.linalg.norm(fj, dim=1, keepdim=True) + 1e-6)
        sim = fi @ fj.T
        print("[DEBUG] match logic executed")
        print("[DEBUG] similarity matrix shape:", tuple(sim.shape))

        # BEV representation에서는 동일 grid index(i==j)가 정상 correspondence일 수 있으므로
        # self-match를 제거하지 않고, 각 셀의 top-k 후보를 모두 RANSAC 입력으로 전달한다.
        k = min(self.match_topk_per_cell, sim.shape[1])
        if k <= 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        topk_sim, topk_j = torch.topk(sim, k=k, dim=1)
        idx_i = torch.arange(sim.shape[0], device=self.device).unsqueeze(1).expand(-1, k).reshape(-1)
        idx_j = topk_j.reshape(-1)

        idx_i_np = idx_i.detach().cpu().numpy()
        idx_j_np = idx_j.detach().cpu().numpy()
        print("[DEBUG] topk_i:", idx_i_np[:10])
        print("[DEBUG] topk_j:", idx_j_np[:10])
        raw_same_ratio = float((idx_i_np == idx_j_np).mean()) if idx_i_np.size > 0 else 0.0
        print("[DEBUG] i==j ratio (topk raw):", raw_same_ratio)
        topk_sim_flat = topk_sim.reshape(-1)
        print(
            "[DEBUG] top-k similarity stats:",
            float(topk_sim_flat.min().item()),
            float(topk_sim_flat.max().item()),
            float(topk_sim_flat.mean().item()),
        )

        xyz_i_t = torch.from_numpy(xyz_i).float().to(self.device)
        xyz_j_t = torch.from_numpy(xyz_j).float().to(self.device)
        cand_pts_i = xyz_i_t[idx_i]
        cand_pts_j = xyz_j_t[idx_j]
        dist = torch.linalg.norm(cand_pts_i - cand_pts_j, dim=1)
        gate_mask = dist < self.spatial_gate_max
        cand_pts_i = cand_pts_i[gate_mask]
        cand_pts_j = cand_pts_j[gate_mask]

        if cand_pts_i.shape[0] == 0:
            print("[DEBUG] num candidate matches:", (0, 3))
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        # RANSAC에 충분한 후보를 제공하되 계산량 제어를 위해 상한을 둔다.
        if cand_pts_i.shape[0] > self.topk_matches:
            scores_flat = sim[idx_i, idx_j][gate_mask]
            keep = torch.argsort(scores_flat, descending=True)[: self.topk_matches]
            cand_pts_i = cand_pts_i[keep]
            cand_pts_j = cand_pts_j[keep]

        pts_i = cand_pts_i.detach().cpu().numpy().astype(np.float32)
        pts_j = cand_pts_j.detach().cpu().numpy().astype(np.float32)
        print("[DEBUG] num candidate matches:", pts_i.shape)
        print("[DEBUG] pts_i sample:", pts_i[:5])
        print("[DEBUG] pts_j sample:", pts_j[:5])
        pts_i_t = torch.from_numpy(pts_i).float()
        pts_j_t = torch.from_numpy(pts_j).float()
        print("[DEBUG] torch.equal(pts_i, pts_j):", torch.equal(pts_i_t, pts_j_t))
        max_abs_diff = (pts_i_t - pts_j_t).abs().max().item() if pts_i_t.numel() > 0 else 0.0
        print("[DEBUG] max_abs_diff:", max_abs_diff)
        sel_same_ratio = float((idx_i_np == idx_j_np).mean()) if idx_i_np.size > 0 else 0.0
        print("[DEBUG] i==j ratio (selected):", sel_same_ratio)
        print("[DEBUG] identical points:", torch.allclose(pts_i_t, pts_j_t))
        return pts_i, pts_j

    def estimate_sim3(self, pts_i, pts_j):
        """
        Umeyama Sim3 registration
        """
        assert pts_i.shape == pts_j.shape

        mu_i = pts_i.mean(dim=0)
        mu_j = pts_j.mean(dim=0)

        X = pts_i - mu_i
        Y = pts_j - mu_j

        H = X.T @ Y

        U, S, Vt = torch.linalg.svd(H)

        R = Vt.T @ U.T

        # reflection fix
        if torch.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        var_i = (X**2).sum()

        scale = torch.trace(torch.diag(S)) / var_i

        t = mu_j - scale * R @ mu_i

        sim3 = torch.eye(4, device=pts_i.device)

        sim3[:3, :3] = scale * R
        sim3[:3, 3] = t

        return sim3

    def _sim3_from_similarity_matrix(self, sim_mat: torch.Tensor) -> pp.LieTensor:
        """
        [4,4] similarity matrix(상단 3x3은 scale*R)를 pypose Sim3로 변환한다.
        R이 수치 오차로 직교가 아니면 SVD로 nearest orthogonal로 투영해 mat2SE3 오류를 방지한다.
        """
        A = sim_mat[:3, :3]
        t = sim_mat[:3, 3]
        scale = torch.det(A).abs().pow(1.0 / 3.0)
        R = A / (scale + 1e-12)
        # R을 직교행렬로 투영 (SVD: R = U @ S @ V^T → R_orth = U @ V^T, det=1 보정)
        try:
            U, _, Vh = torch.linalg.svd(R.unsqueeze(0))
            R = (U @ Vh).squeeze(0)
            if torch.det(R) < 0:
                U_ = U.clone()
                U_[0, :, -1] *= -1
                R = (U_ @ Vh).squeeze(0)
        except Exception:
            R = torch.eye(3, dtype=torch.float32, device=sim_mat.device)

        T = torch.eye(4, dtype=torch.float32, device=sim_mat.device).unsqueeze(0)
        T[0, :3, :3] = R
        T[0, :3, 3] = t
        se3 = pp.mat2SE3(T, atol=1e-5).data
        sim3 = pp.Sim3(torch.cat([se3, scale.reshape(1, 1)], dim=1)).to(self.device)
        return sim3

    def _ransac_sim3(self, src_pts: np.ndarray, dst_pts: np.ndarray):
        """
        3) RANSAC Sim3: outlier에 강한 상대자세 추정을 위해 최소 샘플로 모델을 여러 번 추정한다.
        """
        src = torch.from_numpy(src_pts.astype(np.float32)).to(self.device)
        dst = torch.from_numpy(dst_pts.astype(np.float32)).to(self.device)
        n = src.shape[0]

        if n < max(3, self.ransac_sample_size):
            return self._umeyama_sim3(src_pts, dst_pts)

        best_inlier_mask = None
        best_inlier_count = -1
        best_mean_err = float("inf")
        best_model = None

        for _ in range(self.ransac_iters):
            sample_idx = torch.randperm(n, device=self.device)[: self.ransac_sample_size]
            model = self.estimate_sim3(src[sample_idx], dst[sample_idx])
            A = model[:3, :3]
            t = model[:3, 3]
            pred = src @ A.T + t.unsqueeze(0)
            err = torch.linalg.norm(pred - dst, dim=1)
            inlier_mask = err < self.ransac_inlier_thresh
            inlier_count = int(inlier_mask.sum().item())
            mean_err = float(err[inlier_mask].mean().item()) if inlier_count > 0 else float("inf")

            if inlier_count > best_inlier_count or (inlier_count == best_inlier_count and mean_err < best_mean_err):
                best_inlier_count = inlier_count
                best_mean_err = mean_err
                best_inlier_mask = inlier_mask
                best_model = model

        if best_inlier_mask is None or best_inlier_count < max(3, self.ransac_sample_size):
            return self._umeyama_sim3(src_pts, dst_pts)

        refined_model = self.estimate_sim3(src[best_inlier_mask], dst[best_inlier_mask])
        A = refined_model[:3, :3]
        t = refined_model[:3, 3]
        pred = src @ A.T + t.unsqueeze(0)
        err = torch.linalg.norm(pred - dst, dim=1)
        residual = float(torch.sqrt((err ** 2).mean()).item())
        inlier_ratio = float((err < self.ransac_inlier_thresh).float().mean().item())

        try:
            sim3 = self._sim3_from_similarity_matrix(refined_model)
        except (ValueError, RuntimeError):
            # mat2SE3 실패 시 identity + 나쁜 품질 반환 → BEV edge 추가 스킵
            sim3 = pp.Sim3(torch.tensor([[0, 0, 0, 0, 0, 0, 1]], dtype=torch.float32, device=self.device))
            residual, inlier_ratio = 1e6, 0.0
        return sim3, residual, inlier_ratio

    def _umeyama_sim3(self, src_pts: np.ndarray, dst_pts: np.ndarray):
        """
        3D-3D 대응점에 Umeyama 정합을 적용해 Sim3를 계산한다.
        src(i) -> dst(j) 변환을 반환한다.
        """
        src = src_pts.astype(np.float64)
        dst = dst_pts.astype(np.float64)
        n = src.shape[0]

        mu_src = src.mean(axis=0, keepdims=True)
        mu_dst = dst.mean(axis=0, keepdims=True)
        src_c = src - mu_src
        dst_c = dst - mu_dst

        cov = (dst_c.T @ src_c) / max(n, 1)
        u, s, vt = np.linalg.svd(cov)
        r = u @ vt
        if np.linalg.det(r) < 0:
            vt[-1, :] *= -1
            r = u @ vt

        var_src = np.sum(src_c ** 2) / max(n, 1)
        scale = float(np.sum(s) / max(var_src, 1e-9))
        t = (mu_dst.reshape(3) - scale * r @ mu_src.reshape(3)).astype(np.float64)

        src_pred = (scale * (r @ src.T)).T + t[None, :]
        residual = float(np.sqrt(np.mean(np.sum((src_pred - dst) ** 2, axis=1))))

        # inlier ratio: residual 기준의 상대 임계값
        point_err = np.sqrt(np.sum((src_pred - dst) ** 2, axis=1))
        thr = max(0.15, 2.0 * np.median(point_err))
        inlier_ratio = float((point_err < thr).mean())

        t_torch = torch.from_numpy(t.astype(np.float32)).to(self.device)
        r_torch = torch.from_numpy(r.astype(np.float32)).to(self.device)
        T = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0)
        T[0, :3, :3] = r_torch
        T[0, :3, 3] = t_torch
        se3 = pp.mat2SE3(T, atol=1e-6).data
        sim3 = pp.Sim3(torch.cat([se3, torch.tensor([[scale]], dtype=torch.float32, device=self.device)], dim=1)).to(self.device)
        return sim3, residual, inlier_ratio

    def _compute_quality(self, inlier_ratio: float, residual: float) -> float:
        """
        inlier ratio와 registration residual을 결합하여 [0,1] quality를 계산한다.
        residual이 작고 inlier 비율이 클수록 quality가 커진다.
        """
        residual_term = math.exp(-max(residual, 0.0))
        quality = float(np.clip(0.6 * inlier_ratio + 0.4 * residual_term, 0.0, 1.0))
        return quality

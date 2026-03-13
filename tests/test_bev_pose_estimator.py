import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
try:
    import torch
except ImportError:
    torch = None
try:
    import torch.nn.functional as F
except Exception:
    F = None
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


# 프로젝트 루트를 import path에 추가해 단독 실행을 보장한다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from vista_slam.bev_pose_estimator import BEVPoseEstimator
except Exception as exc:
    BEVPoseEstimator = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def parse_args():
    """테스트 스크립트 인자를 파싱한다."""
    parser = argparse.ArgumentParser(description="BEVPoseEstimator 단독 테스트")
    parser.add_argument("--img_i", type=str, default=None, help="첫 번째 이미지 경로")
    parser.add_argument("--img_j", type=str, default=None, help="두 번째 이미지 경로")
    parser.add_argument("--scene_dir", type=str, default=None, help="동일 scene 이미지 폴더 (자동 pair 선택)")
    parser.add_argument("--gap", type=int, default=5, help="scene_dir 사용 시 프레임 간격")
    parser.add_argument("--bev_resolution", type=float, default=0.1, help="BEV grid 해상도(m/cell)")
    parser.add_argument("--topk_matches", type=int, default=128, help="BEV 매칭 top-k")
    parser.add_argument("--use_pretrained_backbones", action="store_true", help="torch.hub pretrained depth+DINO 백본 연결")
    parser.add_argument("--device", type=str, default="cuda", help="백본 추론 장치(cuda/cpu)")
    parser.add_argument("--show", action="store_true", help="matplotlib 창 표시")
    parser.add_argument(
        "--save_vis",
        type=str,
        default=str(PROJECT_ROOT / "tests" / "artifacts" / "bev_grid_debug.png"),
        help="BEV 시각화 저장 경로",
    )
    return parser.parse_args()


def load_rgb_image(path: str) -> np.ndarray:
    """이미지 파일을 RGB uint8로 로드한다."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def auto_pick_pair_from_scene(scene_dir: str, gap: int):
    """scene 폴더에서 정렬된 두 프레임을 자동 선택한다."""
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    paths = sorted([str(p) for p in Path(scene_dir).glob("*") if p.suffix.lower() in exts])
    if len(paths) < 2:
        raise RuntimeError(f"scene_dir에 이미지가 2장 이상 필요합니다: {scene_dir}")
    i = 0
    j = min(gap, len(paths) - 1)
    return paths[i], paths[j]


def make_synthetic_pair(h: int = 240, w: int = 320):
    """외부 데이터가 없을 때를 위한 합성 이미지 pair를 만든다."""
    base = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.circle(base, (w // 3, h // 2), 40, (255, 120, 60), -1)
    cv2.rectangle(base, (w // 2, h // 3), (w // 2 + 70, h // 3 + 80), (60, 220, 120), -1)
    cv2.line(base, (30, h - 30), (w - 30, 30), (120, 120, 255), 3)
    mat = np.float32([[1, 0, 12], [0, 1, -8]])
    moved = cv2.warpAffine(base, mat, (w, h))
    return base, moved


def bev_to_image(bev_xyz: np.ndarray, bev_feat: np.ndarray, resolution: float) -> np.ndarray:
    """
    BEV 셀 목록(xyz, feature)을 사람이 보기 쉬운 2D 그리드 영상으로 변환한다.
    - 셀 값은 feature L2 norm으로 표현한다.
    """
    if bev_xyz is None or bev_feat is None or len(bev_xyz) == 0:
        return np.zeros((32, 32), dtype=np.float32)

    xy = bev_xyz[:, :2]
    grid = np.floor(xy / resolution).astype(np.int32)
    gx = grid[:, 0] - grid[:, 0].min()
    gy = grid[:, 1] - grid[:, 1].min()
    h = int(gy.max() + 1)
    w = int(gx.max() + 1)
    img = np.zeros((h, w), dtype=np.float32)
    val = np.linalg.norm(bev_feat, axis=1)
    for x, y, v in zip(gx, gy, val):
        img[y, x] = max(img[y, x], float(v))
    if img.max() > 0:
        img = img / img.max()
    return img


def main():
    """BEV pose estimator 단독 추론/검증/시각화를 수행한다."""
    if torch is None:
        raise RuntimeError("torch가 설치되어 있지 않습니다. ViSTA-SLAM 실행 환경에서 테스트를 실행하세요.")
    if BEVPoseEstimator is None:
        raise RuntimeError(f"BEVPoseEstimator import 실패: {_IMPORT_ERROR}")

    args = parse_args()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    # 1) 데이터 로드
    if args.img_i and args.img_j:
        img_i_path, img_j_path = args.img_i, args.img_j
        image_i = load_rgb_image(img_i_path)
        image_j = load_rgb_image(img_j_path)
        print(f"[INFO] 입력 이미지 사용: i={img_i_path}, j={img_j_path}")
    elif args.scene_dir:
        img_i_path, img_j_path = auto_pick_pair_from_scene(args.scene_dir, args.gap)
        image_i = load_rgb_image(img_i_path)
        image_j = load_rgb_image(img_j_path)
        print(f"[INFO] scene_dir 자동 선택: i={img_i_path}, j={img_j_path}")
    else:
        image_i, image_j = make_synthetic_pair()
        print("[WARN] 외부 이미지 미지정 -> 합성 이미지 pair로 테스트합니다.")

    # 2) BEV estimator 초기화
    estimator = BEVPoseEstimator(
        bev_resolution=args.bev_resolution,
        topk_matches=args.topk_matches,
        device=device,
    )
    print("[INFO] BEVPoseEstimator 초기화 완료")

    if args.use_pretrained_backbones:
        print("[INFO] torch.hub pretrained 백본 로딩 시작 (MiDaS + DINOv2)")
        depth_predictor = build_midas_depth_predictor(device)
        dino_extractor = build_dino_feature_extractor(device)
        estimator.depth_predictor = depth_predictor
        estimator.dino_feature_extractor = dino_extractor
        estimator.feature_model = dino_extractor
        print("[INFO] pretrained 백본 연결 완료")

    # 3) 테스트 실행
    sim3, quality = estimator.regress_bev_two_views(image_i, image_j)

    # 4) 출력 확인
    print("Sim3:")
    print(sim3)
    print(f"quality: {quality:.6f}")

    # 5) sanity check
    assert tuple(sim3.shape) == (4, 4), f"Sim3 shape이 (4,4)가 아닙니다: {tuple(sim3.shape)}"
    assert quality >= 0, f"quality가 음수입니다: {quality}"

    # 7) 디버그 로그 출력
    dbg = estimator.last_debug
    print(f"[DEBUG] number of matched BEV cells: {dbg.get('num_matched_cells', -1)}")
    print(f"[DEBUG] registration residual: {dbg.get('registration_residual', float('inf')):.6f}")
    print(f"[DEBUG] inlier ratio: {dbg.get('inlier_ratio', 0.0):.6f}")

    # 6) BEV feature map 시각화
    bev_i = bev_to_image(dbg.get("bev_xyz_i"), dbg.get("bev_feat_i"), args.bev_resolution)
    bev_j = bev_to_image(dbg.get("bev_xyz_j"), dbg.get("bev_feat_j"), args.bev_resolution)

    save_path = Path(args.save_vis)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if plt is not None:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.title("BEV Grid - Frame i")
        plt.imshow(bev_i, cmap="magma")
        plt.axis("off")
        plt.subplot(1, 2, 2)
        plt.title("BEV Grid - Frame j")
        plt.imshow(bev_j, cmap="magma")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"[INFO] BEV 시각화 저장(matplotlib): {save_path}")
        if args.show:
            plt.show()
        else:
            plt.close()
    else:
        # matplotlib이 없을 때도 디버깅용 이미지를 남기기 위해 OpenCV로 저장한다.
        img_i_u8 = (np.clip(bev_i, 0.0, 1.0) * 255.0).astype(np.uint8)
        img_j_u8 = (np.clip(bev_j, 0.0, 1.0) * 255.0).astype(np.uint8)
        h = max(img_i_u8.shape[0], img_j_u8.shape[0])
        w = max(img_i_u8.shape[1], img_j_u8.shape[1])
        canvas_i = np.zeros((h, w), dtype=np.uint8)
        canvas_j = np.zeros((h, w), dtype=np.uint8)
        canvas_i[: img_i_u8.shape[0], : img_i_u8.shape[1]] = img_i_u8
        canvas_j[: img_j_u8.shape[0], : img_j_u8.shape[1]] = img_j_u8
        stacked = np.concatenate([canvas_i, canvas_j], axis=1)
        cv2.imwrite(str(save_path), stacked)
        print(f"[WARN] matplotlib 미설치: OpenCV로 BEV 시각화 저장 -> {save_path}")

    print("[INFO] BEV 단독 테스트 종료 (정상)")


def build_midas_depth_predictor(device):
    """
    torch.hub의 MiDaS small pretrained 모델을 depth predictor wrapper로 만든다.
    반환 함수 입력/출력 형식은 BEVPoseEstimator 계약(np.uint8 RGB -> np.float32 depth)을 따른다.
    """
    if torch is None:
        raise RuntimeError("torch가 없어 depth backbone을 로드할 수 없습니다.")
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", pretrained=True)
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = transforms.small_transform
    midas.to(device).eval()

    def predictor(rgb_uint8: np.ndarray) -> np.ndarray:
        rgb_f = rgb_uint8.astype(np.float32) / 255.0
        inp = transform(rgb_f).to(device)
        with torch.no_grad():
            pred = midas(inp)
            pred = F.interpolate(
                pred.unsqueeze(1),
                size=rgb_uint8.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze(1)
        depth = pred[0].detach().cpu().numpy().astype(np.float32)
        depth = depth - depth.min()
        depth = depth / (depth.max() + 1e-6)
        # 상대 깊이를 metric-like 범위로 재스케일해 BEV 계산 안정화
        depth = 0.5 + 5.0 * depth
        return depth

    return predictor


def build_dino_feature_extractor(device):
    """
    torch.hub의 DINOv2 pretrained ViT를 feature extractor wrapper로 만든다.
    출력은 HxWxC 형태의 dense feature map이다.
    """
    if torch is None:
        raise RuntimeError("torch가 없어 DINO backbone을 로드할 수 없습니다.")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.to(device).eval()
    patch = 14

    def extractor(rgb_uint8: np.ndarray) -> np.ndarray:
        h, w = rgb_uint8.shape[:2]
        # patch 크기에 맞춰 입력 해상도를 정규화
        h_in = max(patch, (h // patch) * patch)
        w_in = max(patch, (w // patch) * patch)
        img = cv2.resize(rgb_uint8, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        x = (x - 0.5) / 0.5
        with torch.no_grad():
            feat_tokens = model.forward_features(x)["x_norm_patchtokens"]  # [1, N, C]
        gh, gw = h_in // patch, w_in // patch
        feat = feat_tokens.reshape(1, gh, gw, -1).permute(0, 3, 1, 2)  # [1,C,gh,gw]
        feat = F.interpolate(feat, size=(h, w), mode="bilinear", align_corners=False)
        feat = feat.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
        return feat

    return extractor


if __name__ == "__main__":
    main()

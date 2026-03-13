import cv2
import numpy as np
import torch
import torch.nn.functional as F


def build_midas_depth_predictor(device: torch.device):
    """
    torch.hub 기반 MiDaS depth predictor를 생성한다.
    입력: RGB uint8(H,W,3), 출력: depth float32(H,W)
    """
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
        depth = 0.5 + 5.0 * depth
        return depth

    return predictor


def build_dino_feature_extractor(device: torch.device):
    """
    torch.hub 기반 DINOv2 dense feature extractor를 생성한다.
    입력: RGB uint8(H,W,3), 출력: float32(H,W,C)
    """
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.to(device).eval()
    patch = 14

    def extractor(rgb_uint8: np.ndarray) -> np.ndarray:
        h, w = rgb_uint8.shape[:2]
        h_in = max(patch, (h // patch) * patch)
        w_in = max(patch, (w // patch) * patch)
        img = cv2.resize(rgb_uint8, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        x = (x - 0.5) / 0.5
        with torch.no_grad():
            feat_tokens = model.forward_features(x)["x_norm_patchtokens"]  # [1,N,C]
        gh, gw = h_in // patch, w_in // patch
        feat = feat_tokens.reshape(1, gh, gw, -1).permute(0, 3, 1, 2)
        feat = F.interpolate(feat, size=(h, w), mode="bilinear", align_corners=False)
        return feat.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)

    return extractor

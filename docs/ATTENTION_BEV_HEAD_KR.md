# AttentionBEVHead 구현 문서

> 파일: `vista_slam/sta_model/sta_model.py`  
> 작성일: 2026-03-13

---

## 1. 개요

`AttentionBEVHead`는 ViSTA-SLAM의 STA 프론트엔드 디코더가 출력하는 잠재 토큰(latent tokens)과 pointmap을 입력으로 받아, **BEV(Bird's-Eye View) descriptor map**을 생성하는 PyTorch 모듈이다.

외부 CUDA 연산 라이브러리나 deformable attention 의존성 없이, 순수 PyTorch만으로 구현한다.

---

## 2. 설계 원칙

| 원칙 | 선택 |
|---|---|
| 의존성 | PyTorch 표준 API만 사용 |
| 기하학적 prior | pointmap 직접 투영으로 BEV pooling (학습 불필요) |
| Attention | `nn.MultiheadAttention` (batch_first=True) |
| 수치 안정성 | num_heads를 dim의 약수로 자동 fallback, clamp_min 처리 |
| 디버깅 | `return_debug=True`로 셀 점유율, 유효 포인트 수 확인 가능 |

---

## 3. 클래스 구조

### 3.1 `CrossAttentionBlock`

단일 Transformer cross-attention 블록. BEV queries가 image tokens에 attend한다.

```
query [B, Q, C]  ─→ LayerNorm ─┐
kv    [B, N, C]  ─→ LayerNorm ─┤→ MHA → + residual → FFN(LN+Linear+GELU+Linear) → + residual
                                          ↑ query                                       ↑
```

- `num_heads=8` 기본값. `dim % num_heads != 0`이면 dim의 약수 중 가장 큰 값으로 자동 조정.
- FFN: LayerNorm → Linear(dim, 4×dim) → GELU → Linear(4×dim, dim).

### 3.2 `AttentionBEVHead`

메인 모듈.

```
dec_tokens [B, N, C]
pointmap   [B, H, W, 3]
        │
        ├─ 1. BEV Geometric Pooling ────────────────────────────────────────────┐
        │    pointmap의 X(좌우), Z(깊이)로 각 픽셀 토큰을 BEV 셀에 scatter-add │
        │    → pooled [B, Q, C],  bev_counts [B, R, R]                          │
        │                                                                        │
        ├─ 2. BEV Query 초기화 ──────────────────────────────────────────────────┘
        │    bev_q = learned_queries [1, Q, C] + geo_proj(pooled)
        │
        ├─ 3. Cross-Attention Refinement (×num_deform_layers)
        │    query = bev_q,  key/value = image tokens
        │    → bev_q [B, Q, C]
        │
        └─ 4. 출력 투영 + reshape
             out_proj: in_dim → out_dim
             reshape: [B, Q, out_dim] → [B, out_dim, R, R]
```

---

## 4. 파라미터

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `in_dim` | 768 | STA decoder 토큰 차원 (dec_embed_dim) |
| `out_dim` | 64 | 출력 BEV descriptor 채널 수 |
| `bev_res` | 128 | BEV 그리드 해상도 (R×R 셀) |
| `range_x` | (-1.5, 1.5) | 카메라 좌표 X 범위 (좌우, 미터) |
| `range_z` | (-1.0, 2.0) | 카메라 좌표 Z 범위 (깊이, 미터) |
| `num_deform_layers` | 4 | cross-attention 블록 수 |
| `num_deform_points` | 4 | 예약 필드 (future sparse sampling용, 현재 미사용) |

---

## 5. 내부 구성 요소 (학습 가능 파라미터)

| 이름 | shape | 역할 |
|---|---|---|
| `bev_queries` | `[1, Q, C]` | 학습 가능한 BEV query embedding. Q = bev_res² |
| `geo_proj` | `Linear(C → C)` | pooled 기하 context를 query 공간으로 투영 |
| `ca_blocks` | `ModuleList[CrossAttentionBlock × L]` | BEV ↔ image token cross-attention |
| `out_proj` | `Linear(C → out_dim)` | 최종 채널 투영 |

버퍼 (학습 불필요):

| 이름 | shape | 내용 |
|---|---|---|
| `bev_grid` | `[R, R, 2]` | 각 셀의 (x, z) 좌표 |
| `bev_coords` | `[Q, 2]` | 위의 flatten 버전 |

---

## 6. BEV 그리드 레이아웃

```
set_bev_range / _create_bev_grid에서 생성:

X = linspace(range_x[0], range_x[1], R)    # 좌→우
Z = linspace(range_z[0], range_z[1], R)
Z = flip(Z)                                  # 가까운 것이 아래, 먼 것이 위 (top-down 관례)

grid[i, j] = (X[i], Z[j])   shape: [R, R, 2]
```

top-down 시각화 시:

```
row 0 (위)  = 가장 먼 Z (far)
row R-1(아래) = 가장 가까운 Z (near)
col 0 (왼) = range_x 최솟값 (left)
col R-1(오른) = range_x 최댓값 (right)
```

---

## 7. BEV Pooling 상세 (`_pool_tokens_into_bev`)

```
입력:
  tokens  [B, HW, C]      STA decoder 공간 토큰
  pts_hw  [B, H, W, 3]    카메라 좌표 pointmap

동작:
  1. px = pts[..., 0]  (X 좌우)
     pz = pts[..., 2]  (Z 깊이)

  2. 유효 마스크 = isfinite(px, pz) AND range 내부

  3. 정수 BEV 인덱스 계산:
       ix = (px - x_min) / (x_max - x_min) * (R-1)   → clamp [0, R-1]
       iz = (pz - z_min) / (z_max - z_min) * (R-1)   → clamp [0, R-1]
       flat_idx = ix * R + iz

  4. scatter_add: 각 BEV 셀에 해당 토큰을 누적
  5. counts로 나눠 mean pooling (빈 셀은 0 유지)

출력:
  pooled  [B, Q, C]    셀별 평균 토큰 (기하 context)
  counts  [B, R, R]    셀별 유효 포인트 수 (debug용)
```

> **주의**: `_pool_tokens_into_bev`는 `@torch.no_grad()` 데코레이터가 붙어 있어 BEV pooling 단계는 gradient 계산에서 제외된다. 따라서 pooled context는 기하학적 hint로만 사용되며, gradient는 cross-attention 단계부터 흐른다.

---

## 8. Forward 흐름 상세

```
dec_tokens: [B, N, C]
pointmap:   [B, H, W, 3] or [B, 3, H, W]

Step 0. pointmap 정규화
  - [B, 3, H, W] 이면 permute → [B, H, W, 3]

Step 1. CLS 토큰 처리
  - N == H*W+1  → dec_tokens[:, 1:, :]  (CLS 제거)
  - N == H*W    → 그대로 사용
  - 그 외       → ValueError

Step 2. pointmap 크기 불일치 시 bilinear resize
  - pointmap [B, H_pm, W_pm, 3] → [B, H, W, 3]

Step 3. _pool_tokens_into_bev
  → pooled [B, Q, C],  bev_counts [B, R, R]

Step 4. BEV query 초기화
  bev_q = bev_queries.expand(B, -1, -1)  # [B, Q, C]
  bev_q = bev_q + geo_proj(pooled)       # 기하 bias 주입

Step 5. Cross-Attention × num_deform_layers
  for blk in ca_blocks:
      bev_q = blk(bev_q, tokens)         # [B, Q, C]

Step 6. 출력
  bev_feat = out_proj(bev_q)             # [B, Q, out_dim]
  bev_feat = reshape → [B, out_dim, R, R]
```

---

## 9. Input / Output 형식

### 입력

| 인자 | shape | 필수 | 설명 |
|---|---|---|---|
| `dec_tokens` | `[B, N, C]` | ✓ | STA decoder 마지막 레이어 토큰. N = H×W 또는 H×W+1 |
| `pointmap` | `[B, H, W, 3]` or `[B, 3, H, W]` | ✓ | 카메라 좌표계 3D 포인트 |
| `image_hw` | `(H, W)` tuple | - | 생략 시 pointmap에서 추론 |
| `return_debug` | `bool` | - | True이면 debug dict 함께 반환 |

### 출력

| 값 | shape | 설명 |
|---|---|---|
| `bev_feat` | `[B, out_dim, bev_res, bev_res]` | BEV descriptor map |
| `debug['bev_counts']` | `[B, R, R]` | 셀당 유효 포인트 수 |
| `debug['valid_ratio']` | float | 유효 셀 비율 (0~1) |
| `debug['num_valid_points']` | int | 유효 포인트 수 (배치 합산) |
| `debug['token_has_cls']` | bool | CLS 토큰 감지 여부 |
| `debug['pooled_feat_norm_mean']` | float | pooled feature L2 norm 평균 |

---

## 10. STA 모델 연결

`SymmetricTwoViewAssociation.__init__` 마지막에 자동으로 초기화된다.

```python
self.bev_head = AttentionBEVHead(in_dim=dec_embed_dim, out_dim=64, bev_res=128)
```

실제 사용 예 (STA forward 이후):

```python
# dec_feat: STA _decode_stereo 출력 마지막 레이어 [B, N, C]
# pts3d:    head_pts 출력 pointmap [B, H, W, 3]

bev_feat, dbg = slam.frontend.bev_head(
    dec_tokens=dec_feat,
    pointmap=pts3d,
    return_debug=True,
)
# bev_feat: [B, 64, 128, 128]
```

BEV 좌표 범위 변경 (실내/실외 스케일에 따라):

```python
slam.frontend.bev_head.set_bev_range(range_x=(-3.0, 3.0), range_z=(-1.0, 5.0))
```

---

## 11. 주요 실패 케이스

### 11-1. Token count mismatch

```
ValueError: AttentionBEVHead: token count 198 does not match HW=196 or HW+1=197.
```

원인: STA 디코더가 pose token을 2개 이상 prefix로 붙이거나, image_hw 인자가 실제 token 해상도와 다를 때.  
해결: `image_hw=(H, W)`를 명시적으로 전달하거나, decoder token 구성 확인.

### 11-2. Pointmap 좌표 범위 불일치

증상: `debug['valid_ratio']`가 0에 가까움. BEV features가 learned queries에만 의존.  
원인: pointmap의 실제 값 범위가 `range_x / range_z`를 벗어날 때 (depth 단위 불일치, normalized depth 입력 등).  
해결:

```python
# pointmap 범위 확인
print(pts3d[..., 0].min(), pts3d[..., 0].max())  # X
print(pts3d[..., 2].min(), pts3d[..., 2].max())  # Z

# 범위 맞게 조정
bev_head.set_bev_range(range_x=(-5, 5), range_z=(0, 10))
```

### 11-3. 빈 BEV 셀 (sparse occupancy)

증상: 일부 셀의 pooled context가 0. Cross-attention 결과가 기하 정보 없이 만들어짐.  
원인: 카메라가 거의 움직이지 않거나, bev_resolution이 너무 작거나, depth range가 너무 좁을 때.  
해결: `bev_res`를 줄이거나 range를 확장. `debug['bev_counts']`를 시각화해 점유 패턴 확인.

---

## 12. Sanity-check snippet

```python
import torch
from vista_slam.sta_model.sta_model import AttentionBEVHead

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

head = AttentionBEVHead(
    in_dim=768,
    out_dim=64,
    bev_res=32,           # 빠른 테스트용으로 32×32
    range_x=(-1.5, 1.5),
    range_z=(-1.0, 2.0),
).to(device)

B, H, W = 2, 14, 14
# CLS 토큰 포함 버전 (N = HW+1)
dec_tokens = torch.randn(B, H * W + 1, 768, device=device)
# 카메라 좌표계 pointmap (실내 스케일 근사)
pointmap   = torch.randn(B, H, W, 3, device=device) * 0.5

bev, dbg = head(dec_tokens, pointmap, return_debug=True)

print("bev_feat shape  :", bev.shape)            # [2, 64, 32, 32]
print("valid_ratio     :", dbg['valid_ratio'])   # > 0 이면 pointmap 범위 OK
print("max bev_counts  :", dbg['bev_counts'].max().item())
print("token_has_cls   :", dbg['token_has_cls']) # True

assert bev.shape == (B, 64, 32, 32)

# [B, 3, H, W] 입력 포맷도 지원 확인
pointmap_chw = pointmap.permute(0, 3, 1, 2)  # [B, 3, H, W]
bev2 = head(dec_tokens, pointmap_chw)
assert bev2.shape == (B, 64, 32, 32)

print("All checks passed.")
```

---

## 13. 향후 확장 포인트

| 항목 | 위치 | 설명 |
|---|---|---|
| Sparse sampling | `num_deform_points` | 현재 미사용. 각 BEV cell이 pointmap에서 k개 후보점만 샘플링하는 deformable-style 확장 포인트 |
| 다중 스케일 BEV | `AttentionBEVHead.__init__` | bev_res를 여러 단계로 구성해 FPN-style 출력 |
| Depth 기반 가중 pooling | `_pool_tokens_into_bev` | scatter_add 시 confidence(conf_map)로 가중치 부여 |
| BEV ↔ BEV self-attention | `ca_blocks` 사이 삽입 | 인접 셀 간 관계 모델링 |

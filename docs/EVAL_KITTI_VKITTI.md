# KITTI / Virtual KITTI 2 평가 가이드

vista-slam을 **KITTI Odometry** 및 **Virtual KITTI 2** 데이터셋에서 실행하는 방법입니다.

---

## 원본 vista-slam과의 비교 (ATE vs KITTI 지표)

| 구분 | 원본 vista-slam (TUM 등) | KITTI 평가 (현재) |
|------|--------------------------|-------------------|
| **지표** | **APE (Absolute Pose Error)** – evo 사용, scale 정렬 후 translation RMSE **[m]** | 동일한 APE **+** KITTI 공식 지표 |
| **의미** | 단일 스케일(미터) 오차, 모노큘러에서 스케일 불확실하므로 scale 정렬 후 RMSE로 비교 | **KITTI 벤치마크/논문과 비교**하려면 아래 공식 지표 사용 |
| **KITTI 공식 지표** | (TUM에서는 사용 안 함) | **Translation error [%]** · **Rotation error [deg/m]** (구간 100~800 m 기준) |

- **지금 출력되는 “ATE” (APE RMSE)**  
  - 원본 vista-slam이 TUM에서 쓰는 것과 **동일한 방식**입니다.  
  - scale을 GT에 맞춘 뒤, 구간 전체에 대한 translation 오차의 RMSE(m)를 보고합니다.  
  - 따라서 **“vista-slam이 KITTI에서 잘 도는지”** 확인하는 용도로는 **맞는 지표**입니다.

- **KITTI 리더보드/논문과 비교할 때**  
  - 공식 벤치마크는 **translation [%]** 와 **rotation [deg/m]** 를 사용합니다.  
  - `evaluation_kitti.py`는 이 두 지표를 함께 계산해 `evaluation_results.txt`와 터미널에 출력합니다.  
  - `avg_traj_rmse.txt`에는 APE RMSE(m)와 함께 `KITTI_trans_percent`, `KITTI_rot_deg_per_m`도 저장됩니다.

정리하면, **ATE(APE RMSE)** 는 원본과 동일한 방식으로 “잘 도는지” 보는 용도이고, **trans % / rot deg/m** 는 KITTI 공식/다른 논문과 숫자 비교할 때 쓰면 됩니다.

---

## 1. KITTI Odometry

KITTI 평가는 **순수 vista-slam**만 사용합니다 (BEV/추가 백본 없음). `evaluation_tumrgbd.py`, `run.py`와 동일하게 `OnlineSLAM`에 STA + loop detector + pose graph만 넘깁니다. [zhangganlin/vista-slam](https://github.com/zhangganlin/vista-slam) 3DV 구현과 동일한 파이프라인입니다.

### 데이터 구조

다운로드: [KITTI Odometry](http://www.cvlibs.net/datasets/kitti/eval_odometry.php)

필요한 디렉터리 구조:

```
<dataset_folder>/
  sequences/
    00/
      image_2/    # 왼쪽 컬러 카메라 (000000.png, 000001.png, ...)
      image_3/    # 오른쪽 (선택)
      calib.txt
    01/
      ...
  poses/
    00.txt        # GT 포즈 (sequences 00–10만 제공)
    01.txt
    ...
```

### Config와 프레임 수 (1000~4500장일 때)

- **keyframe 선택**: `stride`장마다 1장을 keyframe으로 씀. `inputs = [1, 1+stride, 1+2*stride, ...]`.
- **개수 제한**: 이렇게 나온 keyframe 개수가 **`max_view_num`(기본 400)보다 많으면**, 전체 구간 `[0, N-1]`에서 **균등하게 400개만** 사용함 (linspace).
- **예시** (현재 기본값 `stride=3`, `max_view_num=400`):

  | 시퀀스 길이 N | stride별 keyframe 수 | 실제 사용 |
  |---------------|----------------------|-----------|
  | 1000          | (1000-1)/3 ≈ 333     | 333장 전부 |
  | 2500          | ≈ 833                | 400장으로 제한 (균등 샘플) |
  | 4541          | ≈ 1499               | 400장으로 제한 (균등 샘플) |

- **조절**: 더 많은 keyframe을 쓰려면 `configs/kitti.yaml`에서 `max_view_num`을 키우거나, `stride`를 키우면 keyframe 수가 줄어듦 (더 듬성듬성). 메모리/속도에 맞게 조절하면 됨.

### 실행

```bash
# 전체 시퀀스 00–10 평가 (GT 있는 시퀀스만)
python evaluation_kitti.py \
  --config configs/kitti.yaml \
  --dataset_folder /path/to/kitti/odometry/dataset \
  --output output/kitti

# 특정 시퀀스만
python evaluation_kitti.py \
  --config configs/kitti.yaml \
  --dataset_folder /path/to/kitti/odometry/dataset \
  --sequences 00 01 02 \
  --output output/kitti
```

### 출력

- **APE RMSE [m]**: 원본 vista-slam과 동일한 evo 기반 scale-aligned trajectory 오차 (잘 도는지 확인용).
- **KITTI trans [%] / rot [deg/m]**: 공식 벤치마크 지표 (논문/리더보드 비교용).
- `output/<seq>/evaluation_results.txt`, `output/avg_traj_rmse.txt`.

---

## 2. Virtual KITTI 2

### 데이터 구조

다운로드: [Virtual KITTI 2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/)

```
<dataset_folder>/
  Scene01/
    clone/
      frames/rgb/Camera_0/, frames/depth/Camera_0/
    pose.txt, intrinsic.txt
  ...
```

### 실행

```bash
python evaluation_vkitti.py \
  --config configs/vkitti.yaml \
  --dataset_folder /path/to/vkitti2 \
  --output output/vkitti
```

---

## 3. 데이터 검증

```bash
python scripts/check_dataset_layout.py kitti /path/to/kitti/odometry/dataset
python scripts/check_dataset_layout.py vkitti /path/to/vkitti2
```

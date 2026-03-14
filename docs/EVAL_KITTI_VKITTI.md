# KITTI / Virtual KITTI 2 평가 가이드

vista-slam을 **KITTI Odometry** 및 **Virtual KITTI 2** 데이터셋에서 실행하는 방법입니다.

## 1. KITTI Odometry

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

- **image_2**: 왼쪽 컬러 이미지 (기본 사용)
- **poses/XX.txt**: 각 줄이 3×4 행렬 한 개 (world-to-camera), 00–10 시퀀스에만 존재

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

# 오른쪽 카메라 사용
python evaluation_kitti.py ... --camera image_3
```

### 데이터 검증

디렉터리 구조가 올바른지 확인:

```bash
python scripts/check_dataset_layout.py kitti /path/to/kitti/odometry/dataset
```

---

## 2. Virtual KITTI 2

### 데이터 구조

다운로드: [Virtual KITTI 2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/)

필요한 디렉터리 구조:

```
<dataset_folder>/
  Scene01/
    clone/                    # variant (clone, fog, morning 등)
      frames/
        rgb/
          Camera_0/
            rgb_00000.jpg
            rgb_00001.jpg
            ...
        depth/
          Camera_0/
            depth_00000.png
            ...
    pose.txt                  # 또는 poses.txt (Scene 폴더에 있음)
    intrinsic.txt             # 또는 calib.txt
  Scene02/
    ...
```

- **Scene01, 02, 06, 18, 20** 등 시퀀스 사용 가능
- **variant**: clone, fog, morning, overcast, rain, sunset, 15-deg-left 등
- **pose.txt** / **intrinsic.txt**는 각 Scene 폴더(예: Scene01) 직속에 있어야 함

### 실행

```bash
# 기본: Scene01,02,06,18,20 + clone
python evaluation_vkitti.py \
  --config configs/vkitti.yaml \
  --dataset_folder /path/to/vkitti2 \
  --output output/vkitti

# 특정 Scene / variant
python evaluation_vkitti.py \
  --config configs/vkitti.yaml \
  --dataset_folder /path/to/vkitti2 \
  --scenes Scene01 Scene02 \
  --variants clone morning \
  --output output/vkitti

# depth 없이 실행 (dummy depth 사용)
python evaluation_vkitti.py ... --no_depth
```

### 데이터 검증

```bash
python scripts/check_dataset_layout.py vkitti /path/to/vkitti2
```

---

## 3. 출력

- **output/<dataset>_<seq>/**: 각 시퀀스별 결과
  - `evaluation_results.txt`: 트래젝토리 평가 (scale, rotation, translation, APE 통계)
  - `traj.png`: 트래젝토리 시각화
  - 기타 SLAM 저장 데이터 (pose, view graph, ply 등)
- **output/avg_traj_rmse.txt**: 전체 시퀀스 평균 traj RMSE

평가 지표는 **evo** 기반 **APE (Absolute Pose Error)** 트래젝토리 RMSE입니다.

# VISTA-SLAM Pose Graph 엣지 분석 (한국어)

## 1. Pose Graph 엣지가 정의되는 위치

### 1.1 데이터 구조 정의: `vista_slam/pose_graph.py`

**클래스: `PoseGraphEdges`** (5~23행)

- **엣지 저장소**: 모든 pose graph 엣지는 이 클래스 하나에만 저장됩니다.
- **필드**:
  - `self.edges` — `[buffer_size, 2]`, 각 엣지의 (노드 i, 노드 j) 인덱스
  - `self.poses` — `[buffer_size]`, 각 엣지의 **Sim(3) 상대 자세** (pypose `Sim3`)
  - `self.confs` — `[buffer_size, 7]`, 각 엣지의 **가중치** (대각 가중치 행렬용, Sim3 자유도 7에 대응)
- **추가 API**: `add_edge(i, j, se3_ij, conf_ij)`  
  - `(i, j)` 노드 쌍, 상대 자세 `se3_ij`(실제로는 Sim3), confidence `conf_ij`(스칼라면 7차원으로 브로드캐스트됨)를 한 번에 추가합니다.

**요약**: 엣지의 “정의”는 **`pose_graph.py`의 `PoseGraphEdges`** 에 있습니다.  
엣지 타입(scale/pose/loop 등)을 구분하는 필드는 **없고**, 모두 동일한 형식 `(edges, poses, confs)` 로만 저장됩니다.

---

## 2. 새 엣지가 삽입되는 위치

### 2.1 삽입 진입점: `vista_slam/slam.py` — `connect_view_i_j(i, j)`

엣지 추가는 **오직** `connect_view_i_j(i, j)` 내부에서만 이루어지며, 이 메서드는 두 view `i`, `j`를 연결할 때 호출됩니다.

### 2.2 현재 두 가지 엣지 삽입 지점

| 구분 | 위치 (파일:행) | 설명 |
|------|----------------|------|
| **Scale 엣지** | `slam.py` 217~231행 | **같은 view** 내 두 노드 사이. 이미 해당 view에 노드가 있으면(`len(view_to_node[v]) > 1`), 새 노드와 “해당 view의 첫 노드” 사이에 **scale만 있는 Sim3** 엣지를 추가. `add_edge(n_idx, n_idx_other, sim3, edge_weight)` 호출. |
| **Pose 엣지** | `slam.py` 238~239행 | **서로 다른 view**의 두 노드 `node_idx_of_ij[i]`, `node_idx_of_ij[j]` 사이. STA에서 추정한 상대 자세 `sim3_ij`와 confidence `rel_pose_conf_ij`로 `add_edge(..., sim3_ij, rel_pose_conf_ij)` 호출. |

### 2.3 `connect_view_i_j`가 호출되는 곳: `slam.py` — `step()` (262~277행)

- **이웃 엣지**: `farthest_neighbor = max(0, i - neighbor_edge_num)` ~ `i-1` 범위의 `j`에 대해 `connect_view_i_j(i, j)` 호출.
- **루프 클로저 엣지**: `lc_detector.detect_loop(...)` 후 상위 `loop_edge_num`개 후보 `j`에 대해 `connect_view_i_j(i, j)` 호출.

**요약**:  
- **엣지가 “정의”되는 곳**: `pose_graph.py`의 `PoseGraphEdges`.  
- **엣지가 “삽입”되는 곳**: `slam.py`의 `connect_view_i_j()` 내부 두 군데(scale 엣지 1곳, pose 엣지 1곳).  
- **새 엣지 타입을 넣으려면**: `connect_view_i_j()` 안에 추가 로직을 넣거나, 같은 규격으로 `add_edge(...)`를 호출하는 새 코드 경로를 만든 뒤, `step()` 등에서 그 경로를 호출하면 됩니다.

---

## 3. 옵티마이저가 Factor Graph를 만드는 방식

### 3.1 Factor Graph = “노드 + 엣지(관측) + 에러 항”

- **노드**: `PoseGraphNodes.poses` — 각 노드의 **전역 Sim(3) 자세**.
- **엣지(관측)**: `PoseGraphEdges`의 `edges`, `poses` — 노드 쌍과 그 사이의 **관측된 Sim(3) 상대 자세**.
- **에러**: “관측 상대 자세”와 “현재 노드 자세로부터 계산한 상대 자세”의 차이.

### 3.2 옵티마이저 모듈: `vista_slam/pose_graph.py` — `PoseGraphOpt` (69~155행)

- **입력**:  
  - `nodes`: `PoseGraphNodes.poses[:node_num]`  
  - `to_optimize_idxs`: 최적화할 노드 인덱스 (고정 노드 제외).
- **forward(edges, poses)** (104~147행):  
  - 엣지를 “양끝 모두 최적화 / 한쪽만 최적화 / 반대쪽만 최적화” 세 가지로 나눔.  
  - 각각에 대해 `error = poses @ node_i.Inv() @ node_j` (Sim3 기준)로 **에러** 계산.  
  - 모든 엣지에 **동일한 에러 식** 사용 (Sim3 상대 자세 오차의 Log 매핑).  
  - 엣지 타입(scale/pose/loop)을 구분하지 않고, `edges`와 `poses`만 사용합니다.

### 3.3 최적화 호출: `vista_slam/slam.py` — `pose_graph_optimize()` (106~138행)

1. 최적화할 노드 인덱스 `opt_node_idxs` 계산 (최근 창 + 루프 관련 view).
2. `graph = PoseGraphOpt(poses[:node_num], to_optimize_idxs=opt_node_idxs)` 생성.
3. `weight = torch.diag_embed(pose_graph_edges.confs[:edge_num])` — 엣지별 7×7 대각 가중치.
4. `related_mask = graph.get_related_edge_idxs(edges[:edge_num])` — 최적화 구간과 연결된 엣지만 사용.
5. `scheduler.optimize(input=(edges[:edge_num], poses[:edge_num]), weight=weight)` 호출 → 내부에서 `PoseGraphOpt.forward(edges, poses)` 반복 호출.

**요약**:  
- Factor graph는 **`PoseGraphOpt`**가 `edges`/`poses`만 보고 만듭니다.  
- 모든 엣지는 **동일한 Sim3 상대자세 에러**로 처리되며, 차이는 **가중치 `confs`**로만 반영됩니다.  
- 따라서 **같은 (i, j, Sim3, conf) 형식**을 유지하면 새 엣지 타입도 기존 옵티마이저가 그대로 사용합니다.

---

## 4. 새 엣지 타입을 안전하게 넣는 방법 (기존 동작 유지)

### 4.1 유지해야 할 계약

- **저장 형식**: `PoseGraphEdges.add_edge(i, j, sim3_ij, conf_ij)`  
  - `sim3_ij`: pypose `Sim3` (동일 view scale 엣지는 회전/이동 identity + scale만).  
  - `conf_ij`: shape `(7,)` 또는 스칼라(자동 브로드캐스트).
- **옵티마이저**: `PoseGraphOpt.forward(edges, poses)`는 엣지 타입을 보지 않으므로, **새 엣지도 동일한 (노드 i, 노드 j, Sim3, conf) 형태**만 맞추면 됩니다.

### 4.2 수정이 필요한 파일 (최소)

| 파일 | 수정 내용 |
|------|-----------|
| **`vista_slam/pose_graph.py`** | (선택) 엣지 타입을 저장해 시각화/디버깅용으로만 쓸 경우, `PoseGraphEdges`에 `edge_types` 같은 필드 추가. **최적화 로직은 수정 불필요.** |
| **`vista_slam/slam.py`** | 새 엣지 타입을 넣을 **삽입 지점** 추가. 예: `connect_view_i_j()` 내부 또는 `step()`에서 별도 조건으로 `add_edge(...)` 호출. 필요 시 `max_edges` 상한 재계산. |

### 4.3 안전하게 넣는 단계

1. **버퍼 크기**: `slam.py` 33~36행 근처에서 `max_edges`가 `scale_edges_num`, `pose_edges_num`으로 계산됨. 새 엣지 수만큼 개수가 늘어나면 여기 수식을 수정해 `max_edges`를 키웁니다.
2. **삽입 위치**:  
   - **같은 view 내**: `connect_view_i_j()` 안, 기존 scale 엣지 추가 블록(217~231행) 근처에 조건을 나누어 새 타입 추가.  
   - **다른 view 간**: 기존 pose 엣지(238~239행) 뒤에, 또는 별도 함수에서 `add_edge(node_i, node_j, sim3_new, conf_new)` 호출.  
   - **완전히 다른 트리거**(예: 주기적 재정렬, 별도 루프 검출): `step()` 등에서 새 엣지 타입용 함수를 호출하고, 그 함수 안에서만 `add_edge` 호출.
3. **타입 구분이 필요할 때만**:  
   - `PoseGraphEdges`에 `self.edge_types` 리스트나 텐서를 추가하고, `add_edge(..., edge_type=...)` 같이 옵션 인자로 타입을 넘기면 됩니다.  
   - `PoseGraphOpt` / `pose_graph_optimize()`는 수정하지 않아도 됩니다.
4. **시각화/저장**: `scripts/vis_slam_results.py`, `scripts/video.py` 등에서 `view_graph`는 view 간 “연결 여부”만 쓰이므로, 새 엣지가 같은 `(i, j)` 노드 쌍을 쓰면 기존 view graph 재구성 로직에 따라 반영될 수 있습니다. 엣지 타입별 색상 등은 `view_graph` 확장이나 별도 `edge_types` 저장이 있으면 그때 추가하면 됩니다.

### 4.4 수정하면 안 되는 파일 (엣지 형식만 유지할 때)

- **`vista_slam/pose_graph.py`** — `PoseGraphOpt`, `PoseGraphOptAll`의 `forward`, `get_related_edge_idxs`: 시그니처와 Sim3 에러 식을 바꾸지 않으면 기존 동작 유지.
- **`vista_slam/slam.py`** — `pose_graph_optimize()` 내부: 이미 `edges`/`poses`/`confs`만 넘기므로, 새 엣지를 같은 형식으로 추가하면 수정 불필요.

---

## 5. 수정 대상 파일 요약

| 목적 | 반드시 수정할 파일 | 필요 시 수정 |
|------|-------------------|--------------|
| 새 엣지 타입 추가 | **`vista_slam/slam.py`** (삽입 로직 + 가능하면 `max_edges`) | `vista_slam/pose_graph.py` (엣지 타입 메타데이터만) |
| Factor graph 구조/에러 식 변경 | **`vista_slam/pose_graph.py`** (`PoseGraphOpt`) | - |
| 엣지 타입별 시각화/저장 | `scripts/vis_slam_results.py`, `scripts/video.py` | `vista_slam/pose_graph.py` (타입 저장), `slam.py` (저장 시 타입 전달) |

**정리**:  
- **엣지 정의**: `pose_graph.py` — `PoseGraphEdges`.  
- **엣지 삽입**: `slam.py` — `connect_view_i_j()` (및 `step()`에서의 호출).  
- **Factor graph 구성**: `pose_graph.py` — `PoseGraphOpt.forward(edges, poses)` + `slam.py` — `pose_graph_optimize()`.  
- **새 엣지 타입**: 같은 `(i, j, Sim3, conf)` 형식으로 `add_edge`만 호출하고, 필요 시 `max_edges`와 타입 메타데이터만 확장하면 기존 기능을 깨지 않고 추가할 수 있습니다.

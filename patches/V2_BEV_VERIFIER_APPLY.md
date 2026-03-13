# v2 전용: BEV를 pose consistency verifier로만 사용

**v1에는 이 변경을 적용하지 마세요.** v2 브랜치에서만 아래를 적용하세요.

## 1. v2 브랜치 만들기

```bash
git checkout -b v2
# 또는 이미 v2가 있으면: git checkout v2
```

## 2. vista_slam/slam.py 수정 (v2에서만)

### 2-1. __init__ 안 max_edges (한 줄)

**찾을 문자열:**
```python
        bev_edges_num = pose_edges_num if self.use_bev_edge else 0  # STA pose edge와 동일 쌍(i, j)에 BEV edge를 추가
        max_edges = self.max_view_num*(scale_edges_num+pose_edges_num+bev_edges_num) # maximum number of edges
```

**다음으로 교체:**
```python
        # BEV는 새 edge를 추가하지 않고 기존 STA edge weight만 변조(verifier)하므로 edge 수에 포함하지 않음
        max_edges = self.max_view_num*(scale_edges_num+pose_edges_num) # maximum number of edges
```

### 2-2. connect_view_i_j 안 [BEV edge] 블록 전체

**찾을 문자열 (STA edge 추가 직후부터 return True 직전까지):**
```python
        self.pose_graph_edges.add_edge(node_idx_of_ij[i], node_idx_of_ij[j], sim3_ij, rel_pose_conf_ij, edge_type="sta")
        print_msg(f"[PGO] STA edge added {i}->{j}", color=FontColor.PoseGraphOpt)

        # [BEV edge]
        # BEV edge는 long-baseline/loop 구간을 보강하기 위한 "추가 제약"이다.
        # 동일 노드쌍(i, j)에 STA edge + BEV edge를 함께 넣고, PGO가 동시에 최적화한다.
        if self.use_bev_edge:
            baseline = abs(i - j)
            is_loop_edge = (i - j) > self.neighbor_edge_num
            if baseline > self.bev_min_baseline or is_loop_edge:
                bev_sim3_ij, bev_quality = self.regress_bev_two_views(i, j)
                if bev_quality > self.bev_quality_thresh:
                    trans_norm = float(torch.norm(bev_sim3_ij.translation()).item())
                    rot_deg = self._rotation_angle_deg(bev_sim3_ij.rotation().matrix().squeeze(0))
                    if trans_norm < 0.3 and rot_deg < 3.0:
                        print("[BEV] edge rejected (baseline too small)")
                        return None
                    bev_conf = torch.ones(7, device=self.device, dtype=torch.float32) * self.bev_edge_weight
                    print("[BEV] adding pose graph edge:", i, j)
                    print("[BEV] edge weight:", bev_conf)
                    self.pose_graph_edges.add_edge(node_idx_of_ij[i], node_idx_of_ij[j], bev_sim3_ij, bev_conf, edge_type="bev")
                    self.num_bev_edges += 1
                    dbg = self.bev_pose_estimator.last_debug if self.bev_pose_estimator is not None else {}
                    self.bev_inlier_ratios.append(float(dbg.get("inlier_ratio", 0.0)))
                    self.bev_residuals.append(float(dbg.get("registration_residual", float("inf"))))
                    print_msg(
                        f"[PGO] BEV edge added {i}->{j} baseline={baseline} quality={bev_quality:.3f}",
                        color=FontColor.PoseGraphOpt
                    )

        return True
```

**다음으로 교체:**
```python
        self.pose_graph_edges.add_edge(node_idx_of_ij[i], node_idx_of_ij[j], sim3_ij, rel_pose_conf_ij, edge_type="sta")
        sta_edge_idx = self.pose_graph_edges.num_edges - 1
        print_msg(f"[PGO] STA edge added {i}->{j}", color=FontColor.PoseGraphOpt)

        # [BEV pose consistency verifier] — 새 edge 추가 없음, 기존 STA edge weight만 변조
        if self.use_bev_edge:
            baseline = abs(i - j)
            is_loop_edge = (i - j) > self.neighbor_edge_num
            if baseline > self.bev_min_baseline or is_loop_edge:
                bev_sim3_ij, bev_quality = self.regress_bev_two_views(i, j)
                if bev_quality > self.bev_quality_thresh:
                    delta_T = sim3_ij.Inv() @ bev_sim3_ij
                    translation_error = float(torch.norm(delta_T.translation()).item())
                    rotation_error = self._rotation_angle_deg(delta_T.rotation().matrix().squeeze(0))
                    print("[BEV] pose consistency check")
                    print("translation error:", translation_error)
                    print("rotation error:", rotation_error)
                    print("STA pose:", sim3_ij)
                    print("BEV pose:", bev_sim3_ij)
                    w = float(torch.norm(rel_pose_conf_ij).item()) if torch.is_tensor(rel_pose_conf_ij) else float(rel_pose_conf_ij)
                    if translation_error < 0.2 and rotation_error < 5.0:
                        factor = 1.5
                        print("[BEV] pose agreement → weight increased")
                    elif translation_error > 0.5 or rotation_error > 10.0:
                        factor = 0.5
                        print("[BEV] pose disagreement → weight reduced")
                    else:
                        factor = 1.0
                        print("[BEV] neutral")
                    self.pose_graph_edges.scale_edge_conf(sta_edge_idx, factor)
                    print("final edge weight:", w * factor)
        return True
```

## 3. vista_slam/pose_graph.py (v1에 이미 있으면 생략)

v1에 `scale_edge_conf` 메서드가 없으면 추가:

```python
    def scale_edge_conf(self, edge_idx: int, factor: float):
        """Multiply confidence of an existing edge by factor (for BEV verifier weight modulation)."""
        self.confs[edge_idx] = self.confs[edge_idx] * factor
```

## 4. v2 실험 실행

```bash
bash scripts/run_tum_eval_v2_reliable.sh
```

- v1: BEV = 추가 edge (현재 그대로 사용).
- v2: 위 적용 후 BEV = verifier만 (기존 STA edge weight 변조만).

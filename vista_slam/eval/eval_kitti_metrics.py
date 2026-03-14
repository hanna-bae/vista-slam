"""
KITTI Odometry benchmark metrics: translation error (%) and rotation error (deg/m).
See: http://www.cvlibs.net/datasets/kitti/eval_odometry.php
Segments of length 100, 200, ..., 800 meters; errors averaged over all such segments.
"""
import numpy as np


def _path_length(poses):
    """Cumulative path length (meters) from pose positions. poses: list of 4x4."""
    if len(poses) < 2:
        return 0.0
    lengths = []
    for i in range(len(poses) - 1):
        t0 = poses[i][:3, 3]
        t1 = poses[i + 1][:3, 3]
        lengths.append(np.linalg.norm(t1 - t0))
    return np.sum(lengths), np.array(lengths)


def _rotation_angle_deg(R1, R2):
    """Angle in degrees between two rotation matrices (R1, R2 are 3x3)."""
    R_diff = np.dot(R1, R2.T)
    trace = np.trace(R_diff)
    trace = np.clip(trace, -1.0, 3.0)
    angle_rad = np.arccos((trace - 1) / 2)
    return np.degrees(angle_rad)


def kitti_odometry_metrics(traj_est, traj_ref, segment_lengths=None):
    """
    KITTI-style metrics on scale-aligned trajectories.
    traj_est, traj_ref: lists of 4x4 numpy arrays (same length, already scale-aligned).
    segment_lengths: list of segment lengths in meters (default [100, 200, ..., 800]).
    Returns:
        dict with 'trans_error_percent', 'rot_error_deg_per_m', and per-length stats.
    """
    if segment_lengths is None:
        segment_lengths = [100, 200, 300, 400, 500, 600, 700, 800, 1000, 1200, 1400, 1600, 1800, 2000]
    traj_est = [np.asarray(p, dtype=np.float64) for p in traj_est]
    traj_ref = [np.asarray(p, dtype=np.float64) for p in traj_ref]
    n = min(len(traj_est), len(traj_ref))
    if n < 2:
        return {"trans_error_percent": float("nan"), "rot_error_deg_per_m": float("nan")}

    # Cumulative path length for reference (GT)
    seg_dists = []
    for i in range(n - 1):
        seg_dists.append(np.linalg.norm(traj_ref[i + 1][:3, 3] - traj_ref[i][:3, 3]))
    seg_dists = np.array(seg_dists)
    cumlen = np.zeros(n)
    for i in range(1, n):
        cumlen[i] = cumlen[i - 1] + seg_dists[i - 1]
    total_len = cumlen[-1]

    trans_errors = []
    rot_errors = []
    per_length = {}

    for L in segment_lengths:
        if L > total_len:
            continue
        trans_l = []
        rot_l = []
        # All segments of length ~L: start i, end j such that cumlen[j]-cumlen[i] >= L
        for i in range(n):
            j = i + 1
            while j < n and (cumlen[j] - cumlen[i]) < L - 1e-3:
                j += 1
            if j >= n:
                break
            seg_len = cumlen[j] - cumlen[i]
            if seg_len < 1e-3:
                continue
            # Endpoint translation error
            t_est = traj_est[j][:3, 3]
            t_ref = traj_ref[j][:3, 3]
            trans_err = np.linalg.norm(t_est - t_ref) / seg_len * 100.0  # %
            trans_l.append(trans_err)
            trans_errors.append(trans_err)
            # Endpoint rotation error (deg)
            R_est = traj_est[j][:3, :3]
            R_ref = traj_ref[j][:3, :3]
            rot_deg = _rotation_angle_deg(R_est, R_ref)
            rot_err = rot_deg / seg_len  # deg/m
            rot_l.append(rot_err)
            rot_errors.append(rot_err)
        if trans_l:
            per_length[L] = {
                "trans_error_percent": float(np.mean(trans_l)),
                "rot_error_deg_per_m": float(np.mean(rot_l)),
                "num_segments": len(trans_l),
            }

    result = {
        "trans_error_percent": float(np.mean(trans_errors)) if trans_errors else float("nan"),
        "rot_error_deg_per_m": float(np.mean(rot_errors)) if rot_errors else float("nan"),
        "num_segments": len(trans_errors),
        "total_length_m": float(total_len),
        "per_length": per_length,
    }
    return result


def _to_4x4_list(poses):
    """Convert evo trajectory (poses_se3) or list of 4x4 to list of 4x4 numpy."""
    out = []
    for p in poses:
        if hasattr(p, "matrix"):
            out.append(np.asarray(p.matrix(), dtype=np.float64))
        elif hasattr(p, "transformation_matrix"):
            out.append(np.asarray(p.transformation_matrix(), dtype=np.float64))
        else:
            out.append(np.asarray(p, dtype=np.float64))
    return out


def kitti_odometry_metrics_from_aligned(traj_est_aligned, traj_ref_aligned, segment_lengths=None):
    """
    Same as kitti_odometry_metrics but accepts evo-aligned trajectory objects
    (PoseTrajectory3D with .poses_se3). If you have lists of 4x4, use kitti_odometry_metrics.
    """
    if hasattr(traj_est_aligned, "poses_se3"):
        est = _to_4x4_list(traj_est_aligned.poses_se3)
    else:
        est = _to_4x4_list(traj_est_aligned)
    if hasattr(traj_ref_aligned, "poses_se3"):
        ref = _to_4x4_list(traj_ref_aligned.poses_se3)
    else:
        ref = _to_4x4_list(traj_ref_aligned)
    return kitti_odometry_metrics(est, ref, segment_lengths)

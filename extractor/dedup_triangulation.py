#!/usr/bin/env python3
from __future__ import annotations

import sys

import cv2
import numpy as np

def pixel_to_ray(u, v, K, dist):
    pts = np.array([[[u, v]]], dtype=np.float64)
    und = cv2.undistortPoints(pts, K, dist)
    x, y = und[0, 0]
    d = np.array([x, y, 1.0])
    return d / np.linalg.norm(d)


def projection_matrix(R_wc, t_wc, K):
    Rt = np.hstack([R_wc.T, (-R_wc.T @ t_wc).reshape(3, 1)])
    return K @ Rt


def project_point(P, X):
    """Project a world point through P -> pixel (u, v), or None if behind."""
    x = P @ np.append(X, 1.0)
    if x[2] <= 1e-6:
        return None
    return x[:2] / x[2]


def dlt_triangulate(obs):
    """Linear (DLT) triangulation from >=2 (P, u, v) observations."""
    A = []
    for P, u, v in obs:
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    X = Vt[-1]
    if abs(X[3]) < 1e-9:
        return None
    return X[:3] / X[3]


def max_ray_angle(dirs):
    """Largest angle (deg) between any two viewing rays in a cluster."""
    best = 0.0
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            cosang = float(np.clip(dirs[i] @ dirs[j], -1.0, 1.0))
            best = max(best, float(np.degrees(np.arccos(cosang))))
    return best


def reprojection_error(X, obs):
    """Max reprojection error (px) of X across all observations."""
    err = 0.0
    for P, u, v in obs:
        uv = project_point(P, X)
        if uv is None:
            return float("inf")
        err = max(err, float(np.hypot(uv[0] - u, uv[1] - v)))
    return err


def dedup_triangulation(detections, poses, K, dist, cfg,):
    """Cluster detections into unique cups via multi-view triangulation."""
    cup_of_det = [-1] * len(detections)
    cups = []

    # Precompute a projection matrix and ray per detection.
    proj_mats = []
    rays = []
    for frame_idx, name, box, conf in detections:
        R_wc, t_wc = poses[name]
        u = (box[0] + box[2]) / 2.0
        v = (box[1] + box[3]) / 2.0
        proj_mats.append(projection_matrix(R_wc, t_wc, K))
        d_cam = pixel_to_ray(u, v, K, dist)
        d_world = R_wc @ d_cam
        rays.append((t_wc, d_world / np.linalg.norm(d_world)))

    # Greedy multi-view association: each detection joins the cup whose
    # current 3D estimate reprojects closest to it (within assoc_px),
    # otherwise it starts a new cup. This avoids the combinatorial
    # cross-pair triangulation that scatters points for sparse keyframes.
    clusters = []
    for di, (frame_idx, name, box, conf) in enumerate(detections):
        u = (box[0] + box[2]) / 2.0
        v = (box[1] + box[3]) / 2.0
        best_ci, best_err = None, cfg["assoc_px"]
        for ci, cl in enumerate(clusters):
            if frame_idx in cl["frames"]:
                continue  # one detection per cup per frame
            if cl["X"] is not None:
                uv = project_point(proj_mats[di], cl["X"])
                if uv is None:
                    continue
                err = float(np.hypot(uv[0] - u, uv[1] - v))
            else:
                trial = cl["obs"] + [(proj_mats[di], u, v)]
                X = dlt_triangulate(trial)
                if X is None:
                    continue
                err = reprojection_error(X, trial)
            if err < best_err:
                best_err, best_ci = err, ci
        if best_ci is not None:
            cl = clusters[best_ci]
            cl["obs"].append((proj_mats[di], u, v))
            cl["det_indices"].append(di)
            cl["frames"].add(frame_idx)
            X = dlt_triangulate(cl["obs"])
            if X is not None:
                cl["X"] = X
        else:
            clusters.append(
                {
                    "obs": [(proj_mats[di], u, v)],
                    "det_indices": [di],
                    "frames": {frame_idx},
                    "X": None,
                }
            )

    kept = []
    for cl in clusters:
        if len(cl["obs"]) < cfg["min_views"]:
            continue
        X = dlt_triangulate(cl["obs"])
        if X is None:
            continue
        dirs = [rays[di][1] for di in cl["det_indices"]]
        if max_ray_angle(dirs) < cfg["min_angle"]:
            continue
        cl["X"] = X
        kept.append(cl)

    kept.sort(key=lambda c: -len(c["obs"]))
    merged = []
    for cl in kept:
        for m in merged:
            if np.linalg.norm(cl["X"] - m["X"]) < cfg["merge_dist"]:
                m["obs"] += cl["obs"]
                m["det_indices"] += cl["det_indices"]
                m["frames"] |= cl["frames"]
                X = dlt_triangulate(m["obs"])
                if X is not None:
                    m["X"] = X
                break
        else:
            merged.append(cl)

    for ci, cl in enumerate(merged):
        cups.append(
            {
                "pos": cl["X"],
                "views": len(cl["frames"]),
                "det_indices": set(cl["det_indices"]),
            }
        )
        for di in cl["det_indices"]:
            cup_of_det[di] = ci

    if not merged:
        print(
            "  ! no cups passed the view/angle filters "
            "(try lowering min_angle / min_views)",
            file=sys.stderr,
        )
    return cup_of_det, cups

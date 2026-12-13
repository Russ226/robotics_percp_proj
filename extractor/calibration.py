#!/usr/bin/env python3
import csv
import sys
import numpy as np


def load_calibration(path):
    if not path.is_file():
        print(
            f"  ! calibration {path} not found, assuming fx=fy=640, "
            "cx=320, cy=240, no distortion",
            file=sys.stderr,
        )
        K = np.array([[640.0, 0, 320.0], [0, 640.0, 240.0], [0, 0, 1.0]])
        return K, np.zeros(5)

    vals = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, _, val = line.partition(":")
        try:
            vals[key.strip()] = float(val.strip())
        except ValueError:
            continue

    fx = vals.get("Camera.fx", 640.0)
    fy = vals.get("Camera.fy", fx)
    cx = vals.get("Camera.cx", 320.0)
    cy = vals.get("Camera.cy", 240.0)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    dist = np.array(
        [
            vals.get("Camera.k1", 0.0),
            vals.get("Camera.k2", 0.0),
            vals.get("Camera.p1", 0.0),
            vals.get("Camera.p2", 0.0),
            vals.get("Camera.k3", 0.0),
        ]
    )
    return K, dist


def quat_to_rot(qx, qy, qz, qw):
    n = qx * qx + qy * qy + qz * qz + qw * qw
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = qx * qx * s, qy * qy * s, qz * qz * s
    xy, xz, yz = qx * qy * s, qx * qz * s, qy * qz * s
    wx, wy, wz = qw * qx * s, qw * qy * s, qw * qz * s
    return np.array(
        [
            [1 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1 - (xx + yy)],
        ]
    )


def load_poses(path):
    poses = {}
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            name = row["file"]
            t = np.array([float(row["tx"]), float(row["ty"]), float(row["tz"])])
            R = quat_to_rot(
                float(row["qx"]),
                float(row["qy"]),
                float(row["qz"]),
                float(row["qw"]),
            )
            poses[name] = (R, t)
    return poses

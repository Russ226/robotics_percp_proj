#!/usr/bin/env python3
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from dedup_iou import dedup_iou
from dedup_triangulation import dedup_triangulation
from calibration import load_calibration, load_poses

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
CONFIG_NAME = "count_cup_config.json"

DEFAULT_CONFIG = {
    "keyframes": ["extractor/run14_keyframes"],
    "model": "yolov8n.pt",
    "class_name": "cup",
    "conf": 0.25,
    "iou": 0.5,
    "imgsz": 640,
    "device": None,
    "poses": None,
    "calib": "/home/russ/mobile_ros2/src/cupcounter/config/Phone_tuned.yaml",
    "method": "both",
    "assoc_px": 50.0,
    "min_angle": 4.0,
    "merge_dist": 0.10,
    "min_views": 2,
    "track_iou": 0.3,
    "max_age": 5,
    "out": None
}


def load_config(path):
    try:
        loaded = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        sys.exit(f"Could not parse {path}: {exc}")
    if not isinstance(loaded, dict):
        sys.exit(f"{path} must contain a JSON object")

    cfg = dict(DEFAULT_CONFIG)
    cfg.update(loaded)
    return cfg

def find_class_id(names, key):
    key = key.lower()
    for cid, name in names.items():
        if str(name).lower() == key:
            return int(cid)
    return None

def main():
    cfg = load_config(Path(CONFIG_NAME))
    for kf_dir in cfg["keyframes"]:
        run_number = kf_dir.split('/')[-1].split('_')[0]
        kf_dir = Path(kf_dir)
        if not kf_dir.is_dir():
            sys.exit(f"Keyframe directory not found: {kf_dir}")

        poses_path = Path(cfg["poses"]) if cfg["poses"] else kf_dir / "poses.csv"
        poses = load_poses(poses_path) if poses_path.is_file() else {}
        K, dist = load_calibration(Path(cfg["calib"]))

    
        methods = ["triangulation", "iou"]
        if not poses:
            sys.exit(
                f"Triangulation requires poses, but {poses_path} was not found.\n"
                "Generate it with extractor/extract_keyframes.py first, or set "
                '"method": "iou" in the config.'
            )

        if poses:
            images = sorted(
                p for p in kf_dir.iterdir()
                if p.name in poses and p.suffix.lower() in IMAGE_EXTS
            )
        else:
            images = sorted(
                p for p in kf_dir.iterdir()
                if p.suffix.lower() in IMAGE_EXTS and p.name.startswith("kf_")
            )
        if not images:
            sys.exit(f"No keyframe images found in {kf_dir}")

        out_dir = Path(cfg["out"] + run_number) if cfg["out"] else kf_dir / "cup_count"
        out_dir.mkdir(parents=True, exist_ok=True)

        model = YOLO(cfg["model"])
        names = (
            model.names if isinstance(model.names, dict)
            else dict(enumerate(model.names))
        )
        cup_id = find_class_id(names, cfg["class_name"])
        if cup_id is None:
            sys.exit(
                f"Class '{cfg['class_name']}' not found in model '{cfg['model']}'. "
                f"Available classes: {sorted(names.values())}"
            )

        print(f"Model      : {cfg['model']}")
        print(f"Class      : {cfg['class_name']} (id={cup_id})")
        print(f"Methods    : {', '.join(methods)}")
        print(f"Keyframes  : {len(images)} in {kf_dir}")
        print(f"Output     : {out_dir}")
        print()

        detections = []
        per_frame_counts = []

        for frame_idx, img_path in enumerate(images):
            frame = cv2.imread(str(img_path))
            if frame is None:
                print(f"  ! could not read {img_path.name}, skipping", file=sys.stderr)
                continue
            results = model.predict(
                frame,
                conf=cfg["conf"],
                iou=cfg["iou"],
                imgsz=cfg["imgsz"],
                device=cfg["device"],
                classes=[cup_id],
                verbose=False,
            )
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
            else:
                xyxy = np.empty((0, 4), dtype=np.float32)
                confs = np.empty((0,), dtype=np.float32)

            per_frame_counts.append(len(xyxy))
            for box, conf in zip(xyxy, confs):
                detections.append((frame_idx, img_path.name, box, float(conf)))
            print(
                f"  [{frame_idx + 1:3d}/{len(images)}] {img_path.name}: "
                f"{len(xyxy)} cup(s)"
            )

        results_by_method = {}
        if "triangulation" in methods:
            results_by_method["triangulation"] = dedup_triangulation(detections, poses, K, dist, cfg)
        if "iou" in methods:
            results_by_method["iou"] = dedup_iou(detections, cfg)

        
        det_csv = out_dir / "detections.csv"
        with det_csv.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                ["frame_index", "file", "confidence", "x1", "y1", "x2", "y2"]
            )
            for frame_idx, name, box, conf in detections:
                w.writerow(
                    [frame_idx, name, f"{conf:.4f}", f"{box[0]:.1f}",
                    f"{box[1]:.1f}", f"{box[2]:.1f}", f"{box[3]:.1f}"]
                )

        def write_method_outputs(method: str, cup_of_det: list[int], cups: list[dict]) -> Path:
            det_m = out_dir / f"detections_{method}.csv"
            with det_m.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(
                    ["frame_index", "file", "cup_id", "confidence",
                    "x1", "y1", "x2", "y2"]
                )
                for di, (frame_idx, name, box, conf) in enumerate(detections):
                    w.writerow(
                        [frame_idx, name, cup_of_det[di], f"{conf:.4f}",
                        f"{box[0]:.1f}", f"{box[1]:.1f}", f"{box[2]:.1f}",
                        f"{box[3]:.1f}"]
                    )

            cups_m = out_dir / f"cups_{method}.csv"
            with cups_m.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["cup_id", "views", "x", "y", "z"])
                for ci, cup in enumerate(cups):
                    pos = cup["pos"]
                    if pos is None:
                        w.writerow([ci, cup["views"], "", "", ""])
                    else:
                        w.writerow(
                            [ci, cup["views"], f"{pos[0]:.4f}", f"{pos[1]:.4f}",
                            f"{pos[2]:.4f}"]
                        )
            return cups_m

        method_counts = {}
        method_cups_csv = {}
        for method, (cup_of_det, cups) in results_by_method.items():
            method_counts[method] = len(cups)
            method_cups_csv[method] = write_method_outputs(method, cup_of_det, cups)
        total_detections = len(detections)
        max_in_frame = max(per_frame_counts) if per_frame_counts else 0

        comparison_lines = [
            "Cup counting comparison",
            "=======================",
            f"Keyframe directory : {kf_dir}",
            f"Model              : {cfg['model']}",
            f"Class              : {cfg['class_name']} (id={cup_id})",
            f"Frames processed   : {len(per_frame_counts)}",
            f"Total detections   : {total_detections}",
            f"Max cups in a frame: {max_in_frame}",
            "",
            f"{'method':<16}{'unique cups':>12}",
            "-" * 28,
        ]
        for method in methods:
            comparison_lines.append(
                f"{method:<16}{method_counts[method]:>12}"
            )
        if len(methods) == 2:
            diff = method_counts["triangulation"] - method_counts["iou"]
            comparison_lines += [
                "",
                f"triangulation - iou = {diff:+d}",
            ]
        comparison = "\n".join(comparison_lines)
        (out_dir / "comparison.txt").write_text(comparison + "\n")

        summary_lines = [
            f"Keyframe directory : {kf_dir}",
            f"Model              : {cfg['model']}",
            f"Class              : {cfg['class_name']} (id={cup_id})",
            f"Methods            : {', '.join(methods)}",
            f"Frames processed   : {len(per_frame_counts)}",
            f"Total detections   : {total_detections}",
            f"Max cups in a frame: {max_in_frame}",
        ]
        for method in methods:
            summary_lines.append(
                f"Unique cups ({method:<13}): {method_counts[method]}"
            )
            summary_lines.append(f"  cups CSV         : {method_cups_csv[method]}")
        summary_lines += [
            f"Detections CSV     : {det_csv}",
            f"Comparison         : {out_dir / 'comparison.txt'}",
        ]
        summary = "\n".join(summary_lines)
        (out_dir / "summary.txt").write_text(summary + "\n")

        print()
        print(summary)
   
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

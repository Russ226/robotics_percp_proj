import csv
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

CONFIG_NAME = "dense_counter/dense_config.json"

DEFAULT_CONFIG = {
    "frames_root": "dense_counter/frames",
    "runs": None,
    "model": "yolov8n.pt",
    "class_name": "cup",
    "conf": 0.25,
    "iou": 0.5,
    "imgsz": 640,
    "device": None,
    "methods": ["sort", "bytetrack", "reid"],
    "min_hits": 3,
    "out": "dense_counter/run_results",
}

# Experiment name -> ultralytics tracker config.
TRACKER_CONFIGS = {
    "sort": "dense_counter/tracker_configs/sort.yaml",
    "bytetrack": "dense_counter/tracker_configs/bytetrack.yaml",
    "reid": "dense_counter/tracker_configs/reid.yaml",
}


def load_config(path):
    cfg = dict(DEFAULT_CONFIG)
    if path.is_file():
        try:
            loaded = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            sys.exit(f"Could not parse {path}: {exc}")
        if not isinstance(loaded, dict):
            sys.exit(f"{path} must contain a JSON object")
        cfg.update(loaded)
    return cfg


def find_class_id(names, key):
    key = key.lower()
    for cid, name in names.items():
        if str(name).lower() == key:
            return int(cid)
    return None


def load_frames(frames_dir):
    csv_path = frames_dir / "frames.csv"
    if not csv_path.is_file():
        sys.exit(f"frames.csv not found in {frames_dir}; run extract_frames.py first")
    frames = []
    with csv_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            frames.append(frames_dir / row["file"])
    return frames


def run_method(model, frames, method, cup_id, cfg):
    """Track every frame with one backend; return (detections, per_frame_counts).

    Frames are fed one at a time with ``persist=True`` so the tracker keeps its
    state between calls. Passing the whole path list to ``model.track`` made
    ultralytics buffer the entire sequence and balloon past 10 GB RSS, which got
    the process OOM-killed (taking the VS Code window with it). Per-frame keeps
    memory flat regardless of sequence length.
    """
    detections = []  # (frame_idx, file, track_id, conf, box)
    per_frame_counts = []
    for frame_idx, path in enumerate(frames):
        r = model.track(
            source=str(path),
            persist=True,
            tracker=TRACKER_CONFIGS[method],
            conf=cfg["conf"],
            iou=cfg["iou"],
            imgsz=cfg["imgsz"],
            device=cfg["device"],
            classes=[cup_id],
            verbose=False,
        )[0]
        boxes = r.boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            per_frame_counts.append(0)
            continue
        ids = boxes.id.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        per_frame_counts.append(len(ids))
        for tid, box, conf in zip(ids, xyxy, confs):
            detections.append(
                (frame_idx, frames[frame_idx].name, int(tid), float(conf), box)
            )
        if frame_idx % 200 == 0:
            gc.collect()
    return detections, per_frame_counts


def write_method_outputs(out_dir, method, detections, cup_of_det, cups):
    det_m = out_dir / f"detections_{method}.csv"
    with det_m.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["frame_index", "file", "cup_id", "confidence", "x1", "y1", "x2", "y2"]
        )
        for di, (frame_idx, name, _tid, conf, box) in enumerate(detections):
            w.writerow(
                [frame_idx, name, cup_of_det[di], f"{conf:.4f}",
                 f"{box[0]:.1f}", f"{box[1]:.1f}", f"{box[2]:.1f}", f"{box[3]:.1f}"]
            )

    cups_m = out_dir / f"cups_{method}.csv"
    with cups_m.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cup_id", "views", "x", "y", "z"])
        for ci, cup in enumerate(cups):
            w.writerow([ci, cup["views"], "", "", ""])
    return cups_m


def process_run(run, cfg, cup_id):
    frames_dir = Path(cfg["frames_root"]) / run
    frames = load_frames(frames_dir)
    out_dir = Path(cfg["out"]) / run
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {run} ===")
    print(f"Frames     : {len(frames)} in {frames_dir}")
    print(f"Output     : {out_dir}")

    method_counts = {}
    method_cups_csv = {}
    method_stats = {}

    for method in cfg["methods"]:
        model = YOLO(cfg["model"])
        detections, per_frame_counts = run_method(model, frames, method, cup_id, cfg)

        # min_hits filter: drop tracks seen in fewer than N frames.
        frames_per_track = defaultdict(set)
        for frame_idx, _name, tid, _conf, _box in detections:
            frames_per_track[tid].add(frame_idx)
        kept = {
            tid for tid, fs in frames_per_track.items() if len(fs) >= cfg["min_hits"]
        }

        remap = {tid: i for i, tid in enumerate(sorted(kept))}
        cup_of_det = [remap.get(d[2], -1) for d in detections]
        cups = [{"views": len(frames_per_track[tid])} for tid in sorted(kept)]

        method_counts[method] = len(cups)
        method_cups_csv[method] = write_method_outputs(
            out_dir, method, detections, cup_of_det, cups
        )
        method_stats[method] = {
            "detections": len(detections),
            "raw_tracks": len(frames_per_track),
            "max_in_frame": max(per_frame_counts) if per_frame_counts else 0,
        }
        print(
            f"  {method:<10} unique cups: {len(cups):3d}  "
            f"(raw tracks {len(frames_per_track)}, detections {len(detections)})"
        )

    lines = [
        "Dense cup counting comparison",
        "=============================",
        f"Run                : {run}",
        f"Frames processed   : {len(frames)}",
        f"Min hits           : {cfg['min_hits']}",
        "",
        f"{'method':<16}{'unique cups':>12}{'raw tracks':>12}",
        "-" * 40,
    ]
    for method in cfg["methods"]:
        lines.append(
            f"{method:<16}{method_counts[method]:>12}"
            f"{method_stats[method]['raw_tracks']:>12}"
        )
    (out_dir / "comparison.txt").write_text("\n".join(lines) + "\n")

    summary = [
        f"Run                : {run}",
        f"Frames processed   : {len(frames)}",
        f"Min hits           : {cfg['min_hits']}",
    ]
    for method in cfg["methods"]:
        summary.append(f"Unique cups ({method:<10}): {method_counts[method]}")
        summary.append(f"  cups CSV         : {method_cups_csv[method]}")
    summary.append(f"Comparison         : {out_dir / 'comparison.txt'}")
    (out_dir / "summary.txt").write_text("\n".join(summary) + "\n")

    return method_counts


def main():
    cfg = load_config(Path(CONFIG_NAME))

    frames_root = Path(cfg["frames_root"])
    runs = []
    if cfg["runs"]:
        runs = cfg["runs"]

    if not runs:
        sys.exit(f"No runs to process (looked under {frames_root})")

    model = YOLO(cfg["model"])
    names = (
        model.names if isinstance(model.names, dict)
        else dict(enumerate(model.names))
    )
    cup_id = find_class_id(names, cfg["class_name"])
    if cup_id is None:
        sys.exit(
            f"Class '{cfg['class_name']}' not found in '{cfg['model']}'. "
            f"Available: {sorted(names.values())}"
        )

    print(f"Model      : {cfg['model']}")
    print(f"Class      : {cfg['class_name']} (id={cup_id})")
    print(f"Methods    : {', '.join(cfg['methods'])}")
    print(f"Runs       : {', '.join(runs)}")

    for run in runs:
        process_run(run, cfg, cup_id)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

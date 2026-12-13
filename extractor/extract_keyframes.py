from __future__ import annotations
import cv2
import yaml
import csv
import sys
from pathlib import Path

import numpy as np
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, Image

# timestamp  tx ty tz  qx qy qz qw
def load_trajectory(path):
    try:
        data = np.loadtxt(path, dtype=np.float64, ndmin=2)
    except OSError as exc:
        sys.exit(f"Cannot read trajectory file {path}: {exc}")

    if data.size == 0:
        sys.exit(f"Trajectory file {path} is empty (no keyframes were saved).")

    if data.shape[1] != 8:
        sys.exit(
            f"Expected 8 columns in {path}, found {data.shape[1]}. "
            "Is this a TUM trajectory file?"
        )

    # sort by timestamp 
    order = np.argsort(data[:, 0], kind="stable")
    return data[order]

def image_to_array(msg):
    if isinstance(msg, CompressedImage):

        buf = np.frombuffer(msg.data, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

   
    encoding = (msg.encoding or "").lower()
    channels = {"mono8": 1, "8uc1": 1, "rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}
    n_ch = channels.get(encoding)
    if n_ch is None:
        print(f"  ! unsupported encoding '{msg.encoding}', skipping", file=sys.stderr)
        return None

    arr = np.frombuffer(msg.data, dtype=np.uint8)
    expected = msg.height * msg.width * n_ch
    if arr.size < expected:
        print(
            f"  ! short image buffer ({arr.size} < {expected}), skipping",
            file=sys.stderr,
        )
        return None


    if msg.step and msg.step != msg.width * n_ch:
        arr = arr[: msg.step * msg.height].reshape(msg.height, msg.step)
        arr = arr[:, : msg.width * n_ch]
    arr = arr.reshape(msg.height, msg.width, n_ch)

    if n_ch == 1:
        return arr[:, :, 0]
    if encoding == "rgb8":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if encoding == "rgba8":
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if encoding == "bgra8":
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr  


def stamp_to_seconds(msg, fallback_ns):
    stamp = getattr(msg, "header", None)
    if stamp is not None:
        s = stamp.stamp.sec + stamp.stamp.nanosec * 1e-9
        if s > 0:
            return s, False
    return fallback_ns * 1e-9, True


def scan_bag(bag_path,topic,kf_times,tolerance,storage_id):
   
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag_path), storage_id=storage_id),
        ConverterOptions(
            input_serialization_format="cdr", output_serialization_format="cdr"
        ),
    )

    best = {}
    stats = {"images": 0, "matched": 0, "fallback_stamps": 0, "decode_failures": 0}
    warned_fallback = False

    want = topic.strip().strip('"\'').strip()
    if want and not want.startswith("/"):
        want = "/" + want

    seen_topics = set()

    while reader.has_next():
        msg_topic, raw, recv_ns = reader.read_next()
        seen_topics.add(msg_topic)
        if msg_topic != want:
            continue
        stats["images"] += 1

        try:
            msg = deserialize_message(raw, Image)
        except Exception:
            try:
                msg = deserialize_message(raw, CompressedImage)
            except Exception:
                stats["decode_failures"] += 1
                continue

        stamp_s, used_fallback = stamp_to_seconds(msg, recv_ns)
        if used_fallback:
            stats["fallback_stamps"] += 1
            if not warned_fallback:
                print(
                    "  ! some messages have a zero header stamp; "
                    "falling back to bag receive time",
                    file=sys.stderr,
                )
                warned_fallback = True


        idx = int(np.searchsorted(kf_times, stamp_s))
        for i in (idx - 1, idx):
            if not (0 <= i < len(kf_times)):
                continue
            dt = abs(kf_times[i] - stamp_s)
            if dt > tolerance:
                continue
            prev = best.get(i)
            if prev is None or dt < prev[0]:
                arr = image_to_array(msg)
                if arr is None:
                    stats["decode_failures"] += 1
                    continue
                best[i] = (dt, stamp_s, arr)

    stats["matched"] = len(best)
    stats["topics"] = sorted(seen_topics)
    return best, stats


def write_plot(traj, matched, out_path):
    xs, zs = traj[:, 1], traj[:, 3]
    size, margin = 800, 60
    span_x = max(xs.max() - xs.min(), 1e-6)
    span_z = max(zs.max() - zs.min(), 1e-6)
    scale = (size - 2 * margin) / max(span_x, span_z)

    def to_px(x, z):
        px = int(margin + (x - xs.min()) * scale)
        py = int(size - margin - (z - zs.min()) * scale)
        return px, py

    canvas = np.full((size, size, 3), 255, np.uint8)
    pts = np.array([to_px(x, z) for x, z in zip(xs, zs)], np.int32)
    cv2.polylines(canvas, [pts], False, (180, 180, 180), 1, cv2.LINE_AA)

    for i, (x, z) in enumerate(zip(xs, zs)):
        px, py = to_px(x, z)
        if i in matched:
            cv2.circle(canvas, (px, py), 4, (0, 140, 0), -1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, (px, py), 3, (0, 0, 220), 1, cv2.LINE_AA)

    cv2.circle(canvas, to_px(xs[0], zs[0]), 7, (255, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "green = image extracted, red = no image in tolerance",
        (margin, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), canvas)
# /home/russ/mobile_ros2/maps/keyframes
def main():
    tolerance = 0.05
    topic = '/image'
    base_bag = '/home/russ/mobile_ros2/video_bags/'

    keyframe_dir = Path("/home/russ/mobile_ros2/maps/keyframes")
    files = [f for f in keyframe_dir.iterdir() if f.is_file()]
    for file in files:
        keyframe_file_name = str(file).split('/')[-1]
        run_num = keyframe_file_name.split('_')[0]
        bag = base_bag + run_num

        meta = Path(bag + "/metadata.yaml")
        info = yaml.safe_load(meta.read_text())["rosbag2_bagfile_information"]
        storage_id = info.get("storage_identifier", "mcap")

        out_dir = Path("/home/russ/mobile_ros2/extractor/" + run_num + "_keyframes")

        traj = load_trajectory(file)
        kf_times = traj[:, 0]

        print(f"Trajectory : {file}")
        print(f"  keyframes: {len(traj)}")
        print(f"  window   : {kf_times[0]:.6f} .. {kf_times[-1]:.6f} "
            f"({kf_times[-1] - kf_times[0]:.2f} s)")
        print(f"Bag        : {bag}  (storage={storage_id})")
        print(f"Topic      : {topic}")
        print(f"Tolerance  : {tolerance:.3f} s")
        print(f"Output     : {out_dir}")
        print()

        best, stats = scan_bag(bag, topic, kf_times, tolerance, storage_id)

        print(f"Images on topic      : {stats['images']}")
        print(f"Keyframes matched    : {stats['matched']} / {len(traj)}")
        if stats["fallback_stamps"]:
            print(f"  (zero header stamps: {stats['fallback_stamps']})")
        if stats["decode_failures"]:
            print(f"  (decode failures   : {stats['decode_failures']})")

        if stats["images"] == 0:
            print(
                f"\nNo messages found on topic '{topic}'. "
                f"Topics present in the bag: {stats.get('topics', [])}",
                file=sys.stderr,
            )

        missing = [i for i in range(len(traj)) if i not in best]
        if missing:
            print(f"\nNo image within tolerance for {len(missing)} keyframe(s):")
            for i in missing:
                print(f"  kf {i:4d}  t={kf_times[i]:.6f}")

        if not best:
            print("\nNothing to write.", file=sys.stderr)
            return 1

        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in sorted(best):
            dt, stamp_s, arr = best[i]
            name = f"kf_{i:04d}_{kf_times[i]:.6f}.png"
            cv2.imwrite(str(out_dir / name), arr)
            rows.append(
                [i, name, f"{kf_times[i]:.6f}", f"{stamp_s:.6f}", f"{dt:.6f}"]
                + [f"{v:.7f}" for v in traj[i, 1:]]
            )

        csv_path = out_dir / "poses.csv"
        with csv_path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                ["index", "file", "kf_timestamp", "image_timestamp", "dt",
                "tx", "ty", "tz", "qx", "qy", "qz", "qw"]
            )
            w.writerows(rows)

        print(f"\nWrote {len(rows)} image(s) + {csv_path.name} to {out_dir}")

        plot_path = out_dir / "trajectory.png"
        write_plot(traj, set(best), plot_path)
        print(f"Wrote {plot_path}")
            

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

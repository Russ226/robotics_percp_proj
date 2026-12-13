import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, Image


def image_to_array(msg):
    """Convert a sensor_msgs/Image or CompressedImage into a BGR/gray array."""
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
    """Header stamp in seconds, falling back to bag receive time."""
    stamp = getattr(msg, "header", None)
    if stamp is not None:
        s = stamp.stamp.sec + stamp.stamp.nanosec * 1e-9
        if s > 0:
            return s
    return fallback_ns * 1e-9


def read_frames(bag_path, topic, storage_id):
    """Return ([(stamp_s, bgr_array), ...], topics_seen, decode_failures)."""
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag_path), storage_id=storage_id),
        ConverterOptions(
            input_serialization_format="cdr", output_serialization_format="cdr"
        ),
    )

    want = topic.strip().strip('"\'').strip()
    if want and not want.startswith("/"):
        want = "/" + want

    frames = []
    seen_topics = set()
    decode_failures = 0

    while reader.has_next():
        msg_topic, raw, recv_ns = reader.read_next()
        seen_topics.add(msg_topic)
        if msg_topic != want:
            continue

        try:
            msg = deserialize_message(raw, Image)
        except Exception:
            try:
                msg = deserialize_message(raw, CompressedImage)
            except Exception:
                decode_failures += 1
                continue

        arr = image_to_array(msg)
        if arr is None:
            decode_failures += 1
            continue
        frames.append((stamp_to_seconds(msg, recv_ns), arr))

    frames.sort(key=lambda x: x[0])
    return frames, sorted(seen_topics), decode_failures


def main():
    topic = "/image"
    bags = ["run14", "run15", "run16", "run17", "run18", "run19", "run20", "run21", "run24", "run27", "run30", "run33"]
    for bag_n in bags:
        bag = Path("video_bags/" + bag_n)
        if not bag.is_dir():
            sys.exit(f"Bag directory not found: {bag}")

        meta = bag / "metadata.yaml"
        if not meta.is_file():
            sys.exit(f"metadata.yaml not found in {bag}")
        info = yaml.safe_load(meta.read_text())["rosbag2_bagfile_information"]
        storage_id = info.get("storage_identifier", "mcap")

        out_dir = Path("dense_counter/frames/" + bag_n)
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Bag        : {bag}  (storage={storage_id})")
        print(f"Topic      : {topic}")
        print(f"Output     : {out_dir}")

        frames, topics, decode_failures = read_frames(bag, topic, storage_id)
        if not frames:
            sys.exit(
                f"No images found on topic '{topic}'. Topics present: {topics}"
            )

        rows = []
        for idx, (stamp_s, arr) in enumerate(frames):
            name = f"frame_{idx:06d}_{stamp_s:.6f}.png"
            cv2.imwrite(str(out_dir / name), arr)
            rows.append((idx, name, f"{stamp_s:.6f}"))

        with (out_dir / "frames.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "file", "timestamp"])
            w.writerows(rows)

        print(f"Frames     : {len(frames)}")
        if decode_failures:
            print(f"  (decode failures: {decode_failures})")
        print(f"frames.csv : {out_dir / 'frames.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BAG_ROOT = REPO_ROOT / "video_bags"


def resolve_bag(run):
    """Accept a bare run name ('run14'), a relative path or an absolute path."""
    p = Path(run)
    if p.is_dir():
        return p
    candidate = DEFAULT_BAG_ROOT / run
    if candidate.is_dir():
        return candidate
    sys.exit(f"Bag directory not found: {run!r} (also tried {candidate})")


def storage_id_for(bag):
    meta = bag / "metadata.yaml"
    if meta.exists():
        info = yaml.safe_load(meta.read_text())["rosbag2_bagfile_information"]
        return info.get("storage_identifier", "mcap")
    return "mcap"


def image_to_array(msg):
    """Decode a sensor_msgs Image/CompressedImage into a BGR (or gray) numpy array."""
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
        print(f"  ! short image buffer ({arr.size} < {expected}), skipping", file=sys.stderr)
        return None

    if msg.step and msg.step != msg.width * n_ch:
        arr = arr[: msg.step * msg.height].reshape(msg.height, msg.step)
        arr = arr[:, : msg.width * n_ch]
    arr = arr.reshape(msg.height, msg.width, n_ch)

    if n_ch == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if encoding == "rgb8":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if encoding == "rgba8":
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if encoding == "bgra8":
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr


def msg_stamp(msg):
    """Header stamp in seconds, or None if absent/zero."""
    header = getattr(msg, "header", None)
    if header is not None:
        s = header.stamp.sec + header.stamp.nanosec * 1e-9
        if s > 0:
            return s
    return None


def normalize_topic(topic):
    want = topic.strip().strip('"\'').strip()
    if want and not want.startswith("/"):
        want = "/" + want
    return want


def collect_frames(bag, topic, storage_id):
    """Return (frames, stamps, stats). frames = list of decoded BGR arrays,
    stamps = matching header (or receive) timestamps in seconds."""
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag), storage_id=storage_id),
        ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )

    want = normalize_topic(topic)
    frames, stamps = [], []
    stats = {"seen": 0, "decoded": 0, "decode_failures": 0, "seen_topics": set()}

    while reader.has_next():
        msg_topic, raw, recv_ns = reader.read_next()
        stats["seen_topics"].add(msg_topic)
        if msg_topic != want:
            continue
        stats["seen"] += 1

        try:
            msg = deserialize_message(raw, Image)
        except Exception:
            try:
                msg = deserialize_message(raw, CompressedImage)
            except Exception:
                stats["decode_failures"] += 1
                continue

        arr = image_to_array(msg)
        if arr is None:
            stats["decode_failures"] += 1
            continue

        frames.append(arr)
        stamp = msg_stamp(msg)
        stamps.append(stamp if stamp is not None else recv_ns * 1e-9)
        stats["decoded"] += 1

    return frames, stamps, stats


def auto_fps(stamps) -> float:
    if len(stamps) >= 2:
        span = stamps[-1] - stamps[0]
        if span > 0:
            return (len(stamps) - 1) / span
    return 30.0


def write_video(frames, out_path: Path, fps: float, codec: str, scale: float):
    h, w = frames[0].shape[:2]
    if scale and scale != 1.0:
        w, h = int(round(w * scale)), int(round(h * scale))

    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        sys.exit(f"Could not open video writer for {out_path} (codec={codec})")

    for frame in frames:
        if scale and scale != 1.0:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        writer.write(frame)
    writer.release()
    return w, h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run name (e.g. run14) or path to the bag directory")
    ap.add_argument("-o", "--out", help="output .mp4 path (default: <bag>/<run>.mp4)")
    ap.add_argument("--topic", default="/cup_tracker/annotated", help="image topic (default: /image)")
    ap.add_argument("--fps", default="auto", help="'auto' (default) or a constant fps number")
    ap.add_argument("--codec", default="mp4v", help="OpenCV fourcc, e.g. mp4v or avc1 (default: mp4v)")
    ap.add_argument("--scale", type=float, default=1.0, help="spatial scale factor (default: 1.0)")
    ap.add_argument("--storage-id", default=None, help="rosbag2 storage plugin (default: from metadata.yaml)")
    args = ap.parse_args()

    bag = resolve_bag(args.run)
    storage_id = args.storage_id or storage_id_for(bag)
    out_path = Path(args.out) if args.out else bag / f"{bag.name}.mp4"
    if out_path.suffix.lower() not in (".mp4", ".avi", ".mkv", ".mov"):
        out_path = out_path.with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Bag     : {bag}  (storage={storage_id})")
    print(f"Topic   : {normalize_topic(args.topic)}")
    print(f"Output  : {out_path}")

    frames, stamps, stats = collect_frames(bag, args.topic, storage_id)

    if not frames:
        sys.exit(
            f"No frames decoded. Topics in bag: {sorted(stats['seen_topics'])}. "
            f"Tried topic {normalize_topic(args.topic)!r}."
        )

    if args.fps == "auto":
        fps = auto_fps(stamps)
        span = stamps[-1] - stamps[0]
        print(f"Frames  : {stats['decoded']} decoded ({stats['seen']} on topic)")
        print(f"Span    : {span:.2f} s -> auto fps {fps:.2f}")
    else:
        fps = float(args.fps)
        print(f"Frames  : {stats['decoded']} decoded ({stats['seen']} on topic)")
        print(f"FPS     : forced {fps:.2f}")

    if stats["decode_failures"]:
        print(f"  ! {stats['decode_failures']} messages failed to decode")

    w, h = write_video(frames, out_path, fps, args.codec, args.scale)
    print(f"Wrote   : {out_path}  ({w}x{h}, {len(frames)} frames @ {fps:.2f} fps, "
          f"{len(frames) / fps:.2f} s)")


if __name__ == "__main__":
    main()

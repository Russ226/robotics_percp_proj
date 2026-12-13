#!/usr/bin/env python3
"""ROS2 node: dense multi-object cup tracking on a live image stream.

This is the streaming counterpart of ``dense_counter/track_cups.py``. Instead of
walking a folder of extracted PNGs it subscribes to a ``sensor_msgs/Image``
topic, runs YOLO + an Ultralytics tracker on every frame, and publishes the
tracked boxes plus a running unique-cup count.

The association backend is selected with the ``tracker`` parameter:

* ``sort``      - Hungarian assignment on IoU + Kalman motion (OC-SORT backend)
* ``bytetrack`` - two-stage high/low-confidence association
* ``reid``      - appearance embeddings (BoT-SORT with ReID enabled)

Parameters
----------
tracker        : sort | bytetrack | reid   (default: bytetrack)
image_topic    : input sensor_msgs/Image topic (default: /image)
model          : YOLO weights (default: yolov8n.pt)
class_name     : COCO class to keep (default: cup)
conf, iou      : detector thresholds
imgsz          : inference size
device         : torch device string, empty = auto
min_hits       : frames a track must appear in before it counts as a cup
publish_image  : publish an annotated debug image
annotated_topic: topic for the annotated image
count_topic    : topic for the unique-cup count (std_msgs/Int32)
detections_topic: topic for tracked boxes (vision_msgs/Detection2DArray)
tracker_config : override path to the Ultralytics tracker YAML

Usage
-----
    ros2 run cupcounter cup_tracker_node --ros-args -p tracker:=bytetrack
    ros2 launch cupcounter cup_tracker.launch.py tracker:=reid
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Int32
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from ament_index_python.packages import get_package_share_directory

# Experiment name -> Ultralytics tracker config shipped in config/trackers/.
TRACKER_CONFIGS = {
    "sort": "sort.yaml",
    "bytetrack": "bytetrack.yaml",
    "reid": "reid.yaml",
}


def find_class_id(names, key):
    """Return the class id whose name matches ``key`` (case-insensitive)."""
    key = key.lower()
    for cid, name in names.items():
        if str(name).lower() == key:
            return int(cid)
    return None


class CupTrackerNode(Node):
    def __init__(self):
        super().__init__("cup_tracker")

        # ---- parameters -------------------------------------------------
        self.declare_parameter("tracker", "bytetrack")
        self.declare_parameter("image_topic", "/image")
        self.declare_parameter("model", "yolov8n.pt")
        self.declare_parameter("class_name", "cup")
        self.declare_parameter("conf", 0.25)
        self.declare_parameter("iou", 0.5)
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("device", "")
        self.declare_parameter("min_hits", 3)
        self.declare_parameter("publish_image", True)
        self.declare_parameter("annotated_topic", "/cup_tracker/annotated")
        self.declare_parameter("count_topic", "/cup_tracker/count")
        self.declare_parameter("detections_topic", "/cup_tracker/detections")
        self.declare_parameter("tracker_config", "")

        self.tracker = self.get_parameter("tracker").value
        self.image_topic = self.get_parameter("image_topic").value
        self.model_path = self.get_parameter("model").value
        self.class_name = self.get_parameter("class_name").value
        self.conf = float(self.get_parameter("conf").value)
        self.iou = float(self.get_parameter("iou").value)
        self.imgsz = int(self.get_parameter("imgsz").value)
        self.device = self.get_parameter("device").value or None
        self.min_hits = int(self.get_parameter("min_hits").value)
        self.publish_image = bool(self.get_parameter("publish_image").value)
        self.annotated_topic = self.get_parameter("annotated_topic").value
        self.count_topic = self.get_parameter("count_topic").value
        self.detections_topic = self.get_parameter("detections_topic").value
        self.tracker_config = self.get_parameter("tracker_config").value

        if self.tracker not in TRACKER_CONFIGS:
            self.get_logger().error(
                f"Unknown tracker '{self.tracker}'. "
                f"Choose one of {sorted(TRACKER_CONFIGS)}."
            )
            raise SystemExit(2)

        # ---- tracker config path ---------------------------------------
        if self.tracker_config:
            cfg_path = os.path.expanduser(self.tracker_config)
        else:
            try:
                share = get_package_share_directory("cupcounter")
                cfg_path = os.path.join(
                    share, "config", "trackers", TRACKER_CONFIGS[self.tracker]
                )
            except Exception:
                cfg_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "..", "config", "trackers", TRACKER_CONFIGS[self.tracker],
                )
        if not os.path.isfile(cfg_path):
            self.get_logger().error(f"Tracker config not found: {cfg_path}")
            raise SystemExit(2)
        self.cfg_path = cfg_path

        # ---- model ------------------------------------------------------
        from ultralytics import YOLO  # imported late: heavy, and needs torch

        self.model = YOLO(self.model_path)
        names = (
            self.model.names
            if isinstance(self.model.names, dict)
            else dict(enumerate(self.model.names))
        )
        self.cup_id = find_class_id(names, self.class_name)
        if self.cup_id is None:
            self.get_logger().error(
                f"Class '{self.class_name}' not in '{self.model_path}'. "
                f"Available: {sorted(names.values())}"
            )
            raise SystemExit(2)

        # ---- state ------------------------------------------------------
        self.frame_idx = 0
        self.frames_per_track: dict[int, set] = defaultdict(set)
        self.last_count = 0

        # ---- ROS I/O ----------------------------------------------------
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.sub = self.create_subscription(
            Image, self.image_topic, self.on_image, qos
        )
        self.count_pub = self.create_publisher(Int32, self.count_topic, 10)
        self.annotated_pub = (
            self.create_publisher(Image, self.annotated_topic, qos)
            if self.publish_image
            else None
        )
        self.det_pub = self.create_publisher(Detection2DArray, self.detections_topic, 10)

        self.get_logger().info(
            f"cup_tracker up | tracker={self.tracker} ({os.path.basename(cfg_path)}) "
            f"| model={self.model_path} class={self.class_name}(id={self.cup_id}) "
            f"| in={self.image_topic} count={self.count_topic}"
        )

    # ------------------------------------------------------------------
    def on_image(self, msg: Image):
        frame = self._to_bgr(msg)
        if frame is None:
            return

        result = self.model.track(
            source=frame,
            persist=True,
            tracker=self.cfg_path,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=[self.cup_id],
            verbose=False,
        )[0]

        boxes = result.boxes
        ids = np.array([], dtype=int)
        xyxy = np.empty((0, 4), dtype=float)
        confs = np.array([], dtype=float)
        if boxes is not None and len(boxes) > 0 and boxes.id is not None:
            ids = boxes.id.cpu().numpy().astype(int)
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            for tid in ids:
                self.frames_per_track[int(tid)].add(self.frame_idx)

        # Unique cups = tracks seen in at least min_hits frames.
        unique = sum(
            1 for fs in self.frames_per_track.values() if len(fs) >= self.min_hits
        )
        if unique != self.last_count:
            self.last_count = unique
            self.get_logger().info(f"unique cups: {unique}")
        self.count_pub.publish(Int32(data=unique))

        if self.det_pub is not None:
            self.det_pub.publish(self._to_detections(msg, ids, xyxy, confs))

        if self.annotated_pub is not None:
            self.annotated_pub.publish(self._annotate(msg, frame, ids, xyxy, unique))

        self.frame_idx += 1

    # ------------------------------------------------------------------
    def _to_bgr(self, msg: Image):
        """Convert a sensor_msgs/Image into a contiguous BGR uint8 array."""
        encoding = (msg.encoding or "").lower()
        channels = {"mono8": 1, "8uc1": 1, "rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}
        n_ch = channels.get(encoding)
        if n_ch is None:
            self.get_logger().warn(
                f"unsupported encoding '{msg.encoding}', skipping frame",
                throttle_duration_sec=5.0,
            )
            return None

        arr = np.frombuffer(msg.data, dtype=np.uint8)
        expected = msg.height * msg.width * n_ch
        if arr.size < expected:
            self.get_logger().warn(
                f"short image buffer ({arr.size} < {expected}), skipping frame",
                throttle_duration_sec=5.0,
            )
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
        return np.ascontiguousarray(arr)

    def _to_detections(self, msg, ids, xyxy, confs):
        out = Detection2DArray()
        out.header = msg.header
        for tid, box, conf in zip(ids, xyxy, confs):
            det = Detection2D()
            det.header = msg.header
            det.bbox.center.position.x = float((box[0] + box[2]) / 2.0)
            det.bbox.center.position.y = float((box[1] + box[3]) / 2.0)
            det.bbox.size_x = float(box[2] - box[0])
            det.bbox.size_y = float(box[3] - box[1])
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(int(tid))
            hyp.hypothesis.score = float(conf)
            det.results.append(hyp)
            out.detections.append(det)
        return out

    def _annotate(self, msg, frame, ids, xyxy, unique):
        canvas = frame.copy()
        for tid, box in zip(ids, xyxy):
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                canvas, f"cup#{int(tid)}", (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
            )
        cv2.putText(
            canvas, f"cups: {unique}", (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA,
        )

        out = Image()
        out.header = msg.header
        out.height, out.width = canvas.shape[:2]
        out.encoding = "bgr8"
        out.is_bigendian = 0
        out.step = out.width * 3
        out.data = canvas.tobytes()
        return out


def main(args=None):
    rclpy.init(args=args)
    node = CupTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

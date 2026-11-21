#!/usr/bin/env python3
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image


class CompressedToRawNode(Node):
    def __init__(self):
        super().__init__('compressed_to_raw')

        self.declare_parameter('in_topic', '/camera/image_raw/compressed')
        self.declare_parameter('out_topic', '/image')
        in_topic = self.get_parameter('in_topic').value
        out_topic = self.get_parameter('out_topic').value

        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,history=HistoryPolicy.KEEP_LAST,depth=1)

        self.pub = self.create_publisher(Image, out_topic, qos)
        self.sub = self.create_subscription(CompressedImage, in_topic, self.on_image, qos)

        self.get_logger().info(f'{in_topic} (compressed) -> {out_topic} (raw)')

    def on_image(self, msg: CompressedImage):
        try:
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as exc:  
            self.get_logger().warn(f'decode failed: {exc}')
            return
        if bgr is None:
            self.get_logger().warn(f'cv2.imdecode returned None (format={msg.format})')
            return

        out = Image()
        out.header = msg.header
        out.height, out.width = bgr.shape[:2]
        out.encoding = 'bgr8'
        out.is_bigendian = 0
        out.step = out.width * 3
        out.data = bgr.tobytes()
        self.pub.publish(out)


def main():
    rclpy.init()
    node = CompressedToRawNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == '__main__':
    main()

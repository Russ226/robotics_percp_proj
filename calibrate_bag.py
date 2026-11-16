#!/usr/bin/env python3
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, Image

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_board(text):
    a, b = text.lower().split('x')
    return (int(a), int(b))


def make_reader(uri):
    reader = rosbag2_py.SequentialReader()
    for sid in ('mcap', 'sqlite3'):
        try:
            reader.open(
                rosbag2_py.StorageOptions(uri=uri, storage_id=sid),
                rosbag2_py.ConverterOptions('', ''))
            return reader
        except RuntimeError:
            continue
    sys.exit('cannot open bag %s (tried mcap and sqlite3)' % uri)


def iter_message(uri, topic):
    reader = make_reader(uri)
    topics = {t.name: t for t in reader.get_all_topics_and_types()}
    if topic is None:
        cands = [n for n in topics
                 if topics[n].type in ('sensor_msgs/msg/Image',
                                       'sensor_msgs/msg/CompressedImage')]
        if not cands:
            sys.exit('no image topics in bag')
        topic = cands[0]
    if topic not in topics:
        sys.exit('topic %s not in bag (have: %s)' % (topic, list(topics)))
    ttype = topics[topic].type
    msg_cls = Image if ttype == 'sensor_msgs/msg/Image' else CompressedImage
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    while reader.has_next():
        _, data, _ = reader.read_next()
        yield topic, deserialize_message(data, msg_cls)


def detect_black_bars(img, thresh=5.0):
    """Return (x0, x1, y0, y1) of the non-black content region."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cols = g.mean(axis=0)
    rows = g.mean(axis=1)
    x0 = int(np.argmax(cols > thresh))
    x1 = len(cols) - int(np.argmax(cols[::-1] > thresh))
    y0 = int(np.argmax(rows > thresh))
    y1 = len(rows) - int(np.argmax(rows[::-1] > thresh))
    return x0, x1, y0, y1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--topic', default=None)
    ap.add_argument('--crop-bars', action='store_true', default=True)
    ap.add_argument('--no-crop-bars', dest='crop_bars', action='store_false')
    args = ap.parse_args()

    work=os.path.join(HERE, 'calib_bag')
    out=os.path.join(HERE, 'phone_calib.yaml')
    square=0.025
    fps=2.0
    board = parse_board('9x7')
    pattern = (board[0], board[1])
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    objp *= square

    os.makedirs(work, exist_ok=True)
    objpoints, imgpoints = [], []
    shape = None
    last_nsec = None
    interval = 1e9 / fps
    first_crop = (0, 0, 0, 0)

    for topic, msg in iter_message(args.bag, args.topic):
        t = getattr(msg, 'header', None)
        stamp = t.stamp.sec * 1e9 + t.stamp.nanosec if t else None
        if stamp is not None and last_nsec is not None \
                and (stamp - last_nsec) < interval:
            continue
        if stamp is not None:
            last_nsec = stamp

        if isinstance(msg, CompressedImage):
            arr = np.frombuffer(msg.data, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        else:
            img = np.frombuffer(msg.data, np.uint8).reshape(
                msg.height, msg.width, -1)
            if msg.encoding in ('rgb8', 'rgba8'):
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif msg.encoding in ('bgra8',):
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BAYER_BG2BGR) \
                    if 'bayer' in msg.encoding else img.copy()
        if img is None:
            continue
        orig_shape = img.shape[:2]

        crop = (0, img.shape[1], 0, img.shape[0])
        if args.crop_bars:
            x0, x1, y0, y1 = detect_black_bars(img)
            if (x1 - x0) < img.shape[1] * 0.95 or (y1 - y0) < img.shape[0] * 0.95:
                img = img[y0:y1, x0:x1]
                crop = (x0, x1, y0, y1)
                if not objpoints:
                    first_crop = (x0, y0, 0, 0)

        name = os.path.join(args.work, 'frame_%05d.jpg' % len(imgpoints))
        cv2.imwrite(name, img)
        shape = img.shape[:2]
        full_shape = orig_shape if args.crop_bars else shape
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(
            gray, pattern,
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK)
        if not ret:
            os.remove(name)
            continue
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        objpoints.append(objp)
        imgpoints.append(corners)
        print('  ok  %dx%d (crop %s)  #%d' %
              (shape[1], shape[0], crop, len(imgpoints)))

    if len(objpoints) < 10:
        sys.exit('only %d usable frames - need >= 10 good checkerboard views'
                 % len(objpoints))
    full_shape = shape if full_shape is None else full_shape

    print('calibrating from %d frames (%dx%d)...' %
          (len(objpoints), shape[1], shape[0]))
    rms, K, dist, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints, (shape[1], shape[0]), None, None,
        flags=cv2.CALIB_FIX_K3)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    k1, k2, p1, p2 = dist.flatten()[:4]

    x0, _, y0, _ = first_crop if objpoints else (0, 0, 0, 0)
    fx_full, fy_full = fx, fy
    cx_full, cy_full = cx + x0, cy + y0

    print('\n--- calibrated values (rms %.4f px) ---' % rms)
    print('  Camera.fx:      %.6f' % fx_full)
    print('  Camera.fy:      %.6f' % fy_full)
    print('  Camera.cx:      %.6f  (shifted back to full frame)' % cx_full)
    print('  Camera.cy:      %.6f  (shifted back to full frame)' % cy_full)
    print('  Camera.k1-k2:   %.6f %.6f' % (k1, k2))
    print('  Camera.p1-p2:   %.6f %.6f' % (p1, p2))
    print('  Camera.width:   %d' % full_shape[1])
    print('  Camera.height:  %d' % full_shape[0])

    with open(out, 'w') as f:
        f.write('# calibrated from %s (board %s, square %.3f m)\n'
                % (args.bag, board, square))
        f.write('Camera.fx: %.6f\nCamera.fy: %.6f\n' % (fx_full, fy_full))
        f.write('Camera.cx: %.6f\nCamera.cy: %.6f\n' % (cx_full, cy_full))
        f.write('Camera.k1: %.6f\nCamera.k2: %.6f\n' % (k1, k2))
        f.write('Camera.p1: %.6f\nCamera.p2: %.6f\n' % (p1, p2))
        f.write('Camera.k3: 0.0\n')
        f.write('Camera.width: %d\nCamera.height: %d\n' % full_shape[::-1])
    print('written to %s' % args.out)


if __name__ == '__main__':
    main()

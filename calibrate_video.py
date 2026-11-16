
import argparse
import glob
import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEMPLATE = os.path.join(
    HERE, 'src', 'orb_slam3_ros2', 'config', 'monocular', 'Phone.yaml')


def parse_board(text):
    a, b = text.lower().split('x')
    return (int(a), int(b))


def extract_frames(video, fps, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for f in glob.glob(os.path.join(out_dir, 'frame_*.jpg')):
        os.remove(f)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f'cannot open {video}')
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    interval = max(1, int(round(src_fps / fps)))
    n = 0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % interval == 0:
            path = os.path.join(out_dir, 'frame_%03d.jpg' % n)
            cv2.imwrite(path, frame)
            n += 1
        i += 1
    cap.release()
    print('extracted %d frames (%.1f source fps, sample every %d)' %
          (n, src_fps, interval))
    return n


def calibrate(out_dir, board, square):
    pattern = (board[0], board[1])  
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    objp *= square

    objpoints, imgpoints = [], []
    shape = None
    flags = (cv2.CALIB_FIX_K3 |
             cv2.CALIB_ZERO_TANGENT_DIST if False else cv2.CALIB_FIX_K3)

    files = sorted(glob.glob(os.path.join(out_dir, 'frame_*.jpg')))
    for path in files:
        img = cv2.imread(path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        shape = gray.shape[::-1]
        ret, corners = cv2.findChessboardCorners(
            gray, pattern,
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK)
        if not ret:
            print('  skip %s (no board)' % os.path.basename(path))
            continue
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        objpoints.append(objp)
        imgpoints.append(corners)
        print('  ok   %s' % os.path.basename(path))

    if len(objpoints) < 10:
        sys.exit('only %d usable frames - need >= 10 good checkerboard views'
                 % len(objpoints))
    print('calibrating from %d frames (%dx%d image)...'
          % (len(objpoints), *shape))

    rms, K, dist, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints, shape, None, None, flags=flags)

    return rms, K, dist, shape


def write_yaml(template, out_path, K, dist, shape):
    lines = open(template).read().splitlines() if os.path.exists(template) \
        else []
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    k1, k2, p1, p2, k3 = dist.flatten()[:5]
    w, h = shape
    replace = {
        'Camera.fx': '%.6f' % fx,
        'Camera.fy': '%.6f' % fy,
        'Camera.cx': '%.6f' % cx,
        'Camera.cy': '%.6f' % cy,
        'Camera.k1': '%.6f' % k1,
        'Camera.k2': '%.6f' % k2,
        'Camera.p1': '%.6f' % p1,
        'Camera.p2': '%.6f' % p2,
        'Camera.k3': '%.6f' % k3,
        'Camera.width': '%d' % w,
        'Camera.height': '%d' % h,
    }
    out = []
    seen = set()
    for ln in lines:
        key = ln.split(':')[0].strip() if ':' in ln else None
        if key in replace:
            out.append('%s: %s' % (key, replace[key]))
            seen.add(key)
        else:
            out.append(ln)
    if not out:
        out = ['%s: %s' % (k, v) for k, v in replace.items()]
    with open(out_path, 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('\n--- calibrated values --------------------------------------')
    for k in replace:
        print('  %-14s %s' % (k, replace[k]))
    print('written to %s' % out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    board='7x6'
    square=0.025
    fps=2.0
    template=DEFAULT_TEMPLATE
    out=os.path.join(HERE, 'phone_calib.yaml')
    work=os.path.join(HERE, 'calib')
    args = ap.parse_args()

    board = parse_board(board)
    extract_frames(args.video, fps, out)
    rms, K, dist, shape = calibrate(work, board, square)
    print('reprojection RMS: %.4f px  (good < 1.0)' % rms)
    # write_yaml(template, out, K, dist, shape)


if __name__ == '__main__':
    main()

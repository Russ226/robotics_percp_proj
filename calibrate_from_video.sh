#!/usr/bin/env bash
# Calibrate the phone camera from a checkerboard video (e.g. the WhatsApp mp4).
#
# Usage:
#   ./calibrate_from_video.sh /path/to/video.mp4 [board] [square_size_m]
#
# Default checker: 8x6 (i.e. 9x6 corner grid), 30mm squares.
#
# Writes:
#   calib/out.txt           - raw stereo calibration output
#   calib/ost.yaml          - OpenVSLAM-style yaml
# Then you merge the printed values into
#   src/orb_slam3_ros2/config/monocular/Phone.yaml (fx, fy, cx, cy)

set -euo pipefail

VIDEO="${1:?usage: calibrate_from_video.sh video.mp4 [board] [square_size_m]}"
BOARD="${2:-8x6}"
SQUARE="${3:-0.030}"

WORK=calib
mkdir -p "$WORK"
source install/setup.bash 2>/dev/null || true
source /opt/ros/humble/setup.bash 2>/dev/null || true

echo "Extracting frames from $VIDEO ..."
rm -f "$WORK"/frame_*.png
ffmpeg -y -loglevel error -i "$VIDEO" -vf fps=1 "$WORK/frame_%03d.png"
COUNT=$(ls "$WORK"/frame_*.png | wc -l)
echo "  extracted $COUNT frames"

if [[ "$COUNT" -lt 10 ]]; then
    echo "Too few frames to calibrate (need >= 10 good checkerboard views)."
    exit 1
fi

SIZE=(${BOARD//x/ })
SIZE_X=${SIZE[0]}
SIZE_Y=${SIZE[1]}

echo "Running camera_calibration on frames in $WORK ..."
ros2 run camera_calibration cameracalibrator \
    --size "${SIZE_X}x${SIZE_Y}" \
    --square "$SQUARE" \
    --no-service-check \
    image:=/calib_image \
    camera:=/calib_camera

echo ""
echo "Done. Copy Camera info to Phone.yaml: fx, fy, cx, cy, k1..p2."
echo "Results are usually also dumped to $WORK/cam.yaml or printed above."

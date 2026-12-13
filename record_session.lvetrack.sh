#!/usr/bin/env bash

set -u

RUNS_DIR="tracker_runs/sort"
SUFFIX=""
DURATION=""
LIST_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--name)    SUFFIX="_$2"; shift 2 ;;
    -d|--duration) DURATION="$2"; shift 2 ;;
    -l|--list)    LIST_ONLY=1; shift ;;
    -h|--help)
      grep '^#' "$0" | sed 's/^# \{0,1\}//' | head -18
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$RUNS_DIR"


next_num=1
for d in "$RUNS_DIR"/run*/; do
  [ -d "$d" ] || continue
  base=$(basename "$d")
 
  num=$(echo "$base" | sed -n 's/^run\([0-9]\+\).*/\1/p')
  if [ -n "$num" ] && [ "$num" -ge "$next_num" ]; then
    next_num=$((num + 1))
  fi
done

if [ "$LIST_ONLY" -eq 1 ]; then
  echo "Existing runs in $RUNS_DIR:"
  ls -1d "$RUNS_DIR"/run*/ 2>/dev/null | sed 's/^/  /' || echo "  (none)"
  echo "Next run number: run${next_num}"
  exit 0
fi

RUN_NAME="run${next_num}${SUFFIX}"
OUT_DIR="$RUNS_DIR/$RUN_NAME"


TOPICS=(
  /image
  /cup_tracker/annotated
  /cup_tracker/count
  /cup_tracker/detections
)

echo "=============================================================="
echo " Recording video debug bag"
echo " Output : $OUT_DIR"
echo " Topics : ${#TOPICS[@]} (run with -l to list runs)"
echo "=============================================================="

# Source ROS if not already (harmless if repeated). The colcon/ament setup
# scripts reference unbound vars (e.g. COLCON_TRACE), so temporarily disable
# `set -u` while sourcing.
set +u
if [ -z "${ROS_DISTRO:-}" ]; then
  # shellcheck disable=SC1091
  source /opt/ros/jazzy/setup.bash
fi
WS_SETUP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/install/setup.bash"
if [ -f "$WS_SETUP" ]; then
  # shellcheck disable=SC1091
  source "$WS_SETUP"
fi
set -u

DUR_ARGS=()
if [ -n "$DURATION" ]; then
  DUR_ARGS=(--max-bag-duration "$DURATION")
fi

# Record. Use a per-run directory; ros2 bag creates the bag inside OUT_DIR.
# --storage sqlite3 is default and fine. Disable the cache to avoid data loss
# on Ctrl+C for short runs.
ros2 bag record \
  --output "$OUT_DIR" \
  --include-hidden-topics \
  "${DUR_ARGS[@]}" \
  "${TOPICS[@]}"

echo "=============================================================="
echo " Bag saved to: $OUT_DIR"
echo " Files:"
ls -1 "$OUT_DIR" 2>/dev/null | sed 's/^/   /'
echo "=============================================================="

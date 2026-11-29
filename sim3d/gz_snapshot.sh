#!/bin/bash
# Renders the snapshot world (sim3d/gz_snapshot.py) headless and copies one frame per camera to results/t4/.
# Runs in its own gz partition and refuses to start while another gz server is running (a benchmark run).
# usage: bash sim3d/gz_snapshot.sh [world_dir]   (default sim3d/worlds/snapshot_s0)
set -u
cd "$(dirname "$0")/.."
WD="${1:-sim3d/worlds/snapshot_s0}"
if pgrep -f "gz sim -s" > /dev/null; then
  echo "another gz server is running; not starting"; exit 2
fi
export GZ_PARTITION=snapshot
export MESA_D3D12_DEFAULT_ADAPTER_NAME="${G4_GPU:-NVIDIA}"
rm -rf /tmp/gz_snapshot
mkdir -p /tmp/gz_snapshot logs results/t4
timeout 300 gz sim -s -r --headless-rendering --iterations 3000 "$WD/world.sdf" > logs/gz_snapshot.log 2>&1
RC=$?
for cam in chase top; do
  last=$(ls -1 /tmp/gz_snapshot/$cam/*.png 2>/dev/null | tail -1)
  if [ -n "$last" ]; then cp "$last" "results/t4/snapshot_$cam.png"; echo "$cam: $last"; else echo "$cam: no frame"; fi
done
[ -f results/t4/snapshot_chase.png ] && cp results/t4/snapshot_chase.png results/t4/snapshot.png
exit $RC

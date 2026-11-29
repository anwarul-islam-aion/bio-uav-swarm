#!/bin/bash
# Starts Gazebo (server only, paused, headless rendering) on a world and runs sim3d/gz_probe.py against it.
# usage: bash sim3d/gz_probe.sh <world_dir> [gz_probe.py options]
set -u
WD="$1"; shift
cd "$(dirname "$0")/.."
mkdir -p logs results/t4
HEADLESS="${G4_HEADLESS:---headless-rendering}"
export MESA_D3D12_DEFAULT_ADAPTER_NAME="${G4_GPU:-NVIDIA}"
gz sim -s $HEADLESS "$WD/world.sdf" > logs/gz_probe_gz.log 2>&1 &
GZ=$!
sleep "${G4_STARTUP_S:-8}"
python3 sim3d/gz_probe.py --world_dir "$WD" "$@"
RC=$?
kill $GZ 2>/dev/null
sleep 2
pkill -9 -f "gz sim -s" 2>/dev/null                      # the gz server ignored SIGTERM in the 2026-11-20 tests
exit $RC

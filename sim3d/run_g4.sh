#!/bin/bash
# T4 / G4: one Gazebo run in WSL (Ubuntu 22.04, ROS 2 Humble, Gazebo Harmonic; see docs/GAZEBO_SETUP.md).
# The controller server (sim3d/brain_server.py) must already be listening on the Windows side.
# usage: bash sim3d/run_g4.sh <world_dir> <tag> [g_bridge.py options, e.g. --server 172.x.x.1:5555 --T 120]
set -u
WD="$1"; TAG="$2"; shift 2
cd "$(dirname "$0")/.."
mkdir -p logs results/t4
set +u                                                   # ROS setup reads unset variables
source /opt/ros/humble/setup.bash
set -u
HEADLESS="${G4_HEADLESS:---headless-rendering}"          # set G4_HEADLESS="" to render through WSLg instead
# render on the NVIDIA GPU: about 16 ms per tick per drone against 79 ms on the Intel chip (gz_probe, 2026-11-20);
# without this the laptop may pick either adapter
export MESA_D3D12_DEFAULT_ADAPTER_NAME="${G4_GPU:-NVIDIA}"
gz sim -s $HEADLESS "$WD/world.sdf" > "logs/g4_${TAG}_gz.log" 2>&1 &   # starts paused (no -r)
GZ=$!
ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$WD/bridge.yaml" > "logs/g4_${TAG}_bridge.log" 2>&1 &
BR=$!
sleep "${G4_STARTUP_S:-8}"
python3 sim3d/g_bridge.py --world_dir "$WD" --tag "$TAG" "$@" 2>&1 | tee "logs/g4_${TAG}_node.log"
RC=${PIPESTATUS[0]}
kill $BR $GZ 2>/dev/null
sleep 2
pkill -9 -f "gz sim -s" 2>/dev/null                      # the gz server ignored SIGTERM in the 2026-11-20 tests
exit $RC

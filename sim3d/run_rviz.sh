#!/bin/bash
# RViz view for a Gazebo fleet run (display only). Start it next to sim3d/run_g4.sh; closing the RViz
# window stops it.
# usage: bash sim3d/run_rviz.sh <world_dir>
WD="$1"
cd "$(dirname "$0")/.."
mkdir -p logs
set +u
source /opt/ros/humble/setup.bash
python3 sim3d/rviz_fleet.py --world_dir "$WD" > logs/rviz_fleet.log 2>&1 &
VZ=$!
rviz2 -d sim3d/confly_fleet.rviz > logs/rviz2.log 2>&1   # stays open after the run; close the window to stop
kill $VZ 2>/dev/null

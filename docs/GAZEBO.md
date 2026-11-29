# Gazebo + ROS 2 digital twin

The 3-D fleet runs in Gazebo Harmonic with ROS 2 Humble on Ubuntu 22.04 (native, or WSL2 on
Windows). The controller runs as a server on the GPU machine; the Gazebo side steps the world in
lockstep with it.

## How the pieces fit

| Piece | Runs on | What it does |
|---|---|---|
| `sim3d/gen_world.py` | any | Writes the forest world (SDF), the ROS-Gazebo topic map (`bridge.yaml`) and the ground truth (`forest.json`) |
| `sim3d/brain_server.py` | GPU host | Runs the same `SwarmController` as the planar simulator and answers one JSON line per 9 ms tick over TCP |
| `sim3d/run_g4.sh` | Ubuntu | Starts Gazebo (server only, paused), the ROS-Gazebo bridge and the bridge node |
| `sim3d/g_bridge.py` | Ubuntu, ROS 2 | Lockstep loop: sensors → server → velocity commands → step the world by 9 ms → wait for new images |
| `sim3d/looming3d.py` | both | Looming from the two depth cameras plus the gyro; neighbours confirmed by the depth images |
| `sim3d/g4_matrix.py` | GPU host | Runs every forest × controller: starts the server, calls the Gazebo side, scores the results |
| `sim3d/analyze_g4.py` | any | Contacts, goal reached, time, clearance, saccades, slot error; paired per UAV |
| `sim3d/rviz_fleet.py`, `run_rviz.sh` | Ubuntu | Live RViz view of the fleet |
| `tools/fig/anim_fleet.py` | any | Top-view animation of a logged run |

## The task

- Five UAVs start in an arrow formation at 1.5 m altitude and fly towards +x through a forest band
  (x 4–34 m, |y| ≤ 10 m, 0.15 trees/m², radii 0.15–0.30 m) to the goal line at x = 38 m.
  Time limit 120 s. The dense condition uses 0.25 trees/m².
- No GPS, no map, no communication. Each UAV gets looming and neighbours from its own cameras, the
  gyro, a compass heading for the goal direction, and an altimeter for height hold.
- Odometry is logged for scoring only. A tree contact is counted geometrically and never ends a run.
- The main airframe is a kinematic body (body-frame velocity control), which can turn as fast as a
  saccade needs. A quadrotor with realistic yaw inertia is available with `--dynamics multicopter`.

## Install (Ubuntu 22.04 or WSL2)

1. On Windows, Ubuntu in WSL2: `wsl --install -d Ubuntu-22.04`. Optional mirrored networking in
   `%UserProfile%\.wslconfig` lets WSL reach the Windows server on 127.0.0.1:
   ```
   [wsl2]
   networkingMode=mirrored
   ```
   Without it, `g4_matrix.py --wsl_server_host auto` finds the Windows address by itself.
2. ROS 2 Humble:
   ```bash
   sudo apt update && sudo apt install -y software-properties-common curl
   sudo add-apt-repository -y universe
   sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
   echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
   sudo apt update && sudo apt install -y ros-humble-ros-base python3-numpy
   ```
3. Gazebo Harmonic and the Humble–Harmonic bridge:
   ```bash
   sudo curl https://packages.osrfoundation.org/gazebo.gpg --output /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
   echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/gazebo-stable.list > /dev/null
   sudo apt update && sudo apt install -y gz-harmonic ros-humble-ros-gzharmonic
   sudo apt install -y python3-gz-transport13 python3-gz-msgs10
   ```
4. Check:
   ```bash
   gz sim --version
   source /opt/ros/humble/setup.bash && ros2 pkg list | grep ros_gz_bridge
   python3 -c "from gz.transport13 import Node; print('gz python ok')"
   ```

## Run

From the GPU host, with the core environment:

```bash
# first check: one UAV, reflex, 30 s
python sim3d/g4_matrix.py --seeds 0 --kinds reflex --drones 1 --T 30

# fleet: three forests x four controllers, five UAVs
python sim3d/g4_matrix.py --seeds 0,1,2 --kinds straight,reflex,brain_sacc,brain_rule

# lower write-in gain
python sim3d/g4_matrix.py --seeds 0,1,2 --kinds brain_sacc --loom_gain 0.1

# dense forests
python sim3d/g4_matrix.py --seeds 10,11,12 --kinds straight,reflex,brain_sacc --loom_gain 0.1 --density 0.25

# animation of a logged run
python -I tools/fig/anim_fleet.py --world forest_s2_kin --brain brain_sacc_lg0.1
```

`--dry_run` prints the commands without running them. Worlds are generated if missing.

**Cost.** The connectome runs slower than real time: five brains take roughly 10–20 s of wall time
per simulated second plus rendering, so a 120 s fleet run takes about 30–40 minutes on a 4 GB
laptop GPU. Run one GPU job at a time, and keep the Gazebo viewer closed during scored runs.

## Measured interface properties

| Item | Result |
|---|---|
| Depth convention | Planar depth along the optical axis (measured / ray-cast = 1.0001) |
| Timing | A fresh frame from every sensor on every 9 ms tick; sim time from odometry stamps |
| Rendering cost | 12–15 ms per tick per UAV with two depth cameras on an RTX 3050 Ti |
| Own body in view | No; the nearest depth seen is the nearest tree |
| Kinematic body | 0.5 m/s with 1 rad/s yaw flies a 0.5000 m circle |
| Camera looming vs planar formula | r = 0.94–0.98, larger side agrees 100 %; scaled by 0.586 into planar units |
| Neighbour detection | precision 1.0, recall 0.99 |
| Server round trip | 0.3 ms; same commands as the direct controller |

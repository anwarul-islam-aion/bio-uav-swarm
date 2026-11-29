"""T4 / G2: generate a Gazebo (Harmonic) forest world with N drones, the ros_gz_bridge config and the
ground-truth file used for scoring.

Task (3-D check of the planar controllers): N drones start in an arrow formation (a leader at x = 0, pairs behind;
--formation line: side by side at x = 0), altitude 1.5 m, heading
+x, and must cross a forest band (x 4-34 m, |y| <= 10 m) to the goal line x = 38 m. Trees are vertical
cylinders (radius 0.15-0.30 m, 6 m tall), visual only (contacts are scored geometrically from odometry,
so a contact never ends a run). Each drone carries two depth cameras (yaw +-45 deg, 90 deg FOV, 64 x 48:
together the frontal hemifield) and an IMU, all at the control rate (111.1 Hz).
Neighbours (--neighbours):
  depth  default. Other drones are found by the bridge from their odometry, kept only if inside a camera's
         view and confirmed by the depth image (nothing nearer in front of them); the distance is the depth
         measurement. Stands in for a drone detector on the depth camera.
  seg    two semantic segmentation cameras per drone as well (labels: drones 1, trees 2). On the WSL test
         machine (2026-11-20) their label maps were all zero and each cost about 60 ms per tick.

Dynamics:
  multicopter  quadrotor (X3-like inertia, 4 rotors, MulticopterMotorModel) under Gazebo's
               MulticopterVelocityControl (body-frame forward / vertical velocity + yaw rate); r_uav 0.25 m
  kinematic    a gravity-free body moved by the VelocityControl system (exact planar kinematics, r_uav 0.1 m,
               the planar simulators' drone)
Writes <out>/world.sdf, <out>/bridge.yaml, <out>/forest.json.

  envs/core/Scripts/python.exe -I sim3d/gen_world.py --seed 0 --out sim3d/worlds/forest_s0
"""
import argparse
import json
from pathlib import Path

import numpy as np

CTRL_DT = 0.009
PHYS_STEP = 0.001
X_CAM = {"multicopter": 0.25, "kinematic": 0.11}        # camera position ahead of the body centre (m)
CAMS = [("l", np.pi / 4), ("r", -np.pi / 4)]


def place_trees(rng, density, x0, x1, ymax, r_uav):
    area = (x1 - x0) * 2 * ymax
    n = int(round(density * area))
    trees = []
    tries = 0
    while len(trees) < n and tries < 200000:
        tries += 1
        p = np.array([rng.uniform(x0, x1), rng.uniform(-ymax, ymax)])
        r = rng.uniform(0.15, 0.30)
        if all(np.hypot(*(p - q[:2])) - r - q[2] > 2 * r_uav + 0.5 for q in trees):
            trees.append((float(p[0]), float(p[1]), float(r)))
    return trees


def start_positions(n, formation, spacing):
    """Start (x, y) of n drones, all heading +x. arrow: a leader at the origin, then pairs behind it, row k at
    x = -k * spacing, y = +-k * spacing (5 drones: 1, 2, 2, like a flying fleet). line: side by side on
    x = 0, y from -4 to 4 m (the layout of the runs before 2026-11-20)."""
    if n == 1:
        return [(0.0, 0.0)]
    if formation == "line":
        return [(0.0, float(y)) for y in np.linspace(-4, 4, n)]
    out = [(0.0, 0.0)]
    k = 1
    while len(out) < n:
        for side in (1, -1):
            if len(out) < n:
                out.append((-k * spacing, side * k * spacing))
        k += 1
    return out


def tree_sdf(i, x, y, r):
    return f"""
    <model name="tree_{i}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} 3.0 0 0 0</pose>
      <link name="link">
        <visual name="v">
          <geometry><cylinder><radius>{r:.3f}</radius><length>6.0</length></cylinder></geometry>
          <material><ambient>0.35 0.25 0.15 1</ambient><diffuse>0.35 0.25 0.15 1</diffuse></material>
        </visual>
      </link>
      <plugin filename="gz-sim-label-system" name="gz::sim::systems::Label"><label>2</label></plugin>
    </model>"""


def sensors_sdf(name, x_cam, w, h, seg=False):
    out = []
    for side, yaw in CAMS:
        cam = f"""<camera>
            <horizontal_fov>{np.pi / 2:.6f}</horizontal_fov>
            <image><width>{w}</width><height>{h}</height>{{fmt}}</image>
            <clip><near>0.05</near><far>10.0</far></clip>{{extra}}
          </camera>"""
        out.append(f"""
        <sensor name="depth_{side}" type="depth_camera">
          <pose>{x_cam} 0 0 0 0 {yaw:.6f}</pose>
          <topic>/{name}/depth_{side}</topic>
          <update_rate>{1 / CTRL_DT:.3f}</update_rate>
          <always_on>1</always_on>
          {cam.format(fmt="<format>R_FLOAT32</format>", extra="")}
        </sensor>""")
        if seg:
            out.append(f"""
        <sensor name="seg_{side}" type="segmentation">
          <pose>{x_cam} 0 0 0 0 {yaw:.6f}</pose>
          <topic>/{name}/seg_{side}</topic>
          <update_rate>{1 / CTRL_DT:.3f}</update_rate>
          <always_on>1</always_on>
          {cam.format(fmt="", extra="<segmentation_type>semantic</segmentation_type>")}
        </sensor>""")
    out.append(f"""
        <sensor name="imu" type="imu">
          <topic>/{name}/imu</topic>
          <update_rate>{1 / CTRL_DT:.3f}</update_rate>
          <always_on>1</always_on>
        </sensor>""")
    return "".join(out)


def odom_sdf(name):
    return f"""
      <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
        <odom_frame>world</odom_frame>
        <robot_base_frame>{name}</robot_base_frame>
        <dimensions>3</dimensions>
        <odom_publish_frequency>{1 / PHYS_STEP:.0f}</odom_publish_frequency>
        <odom_topic>/{name}/odometry</odom_topic>
      </plugin>
      <plugin filename="gz-sim-label-system" name="gz::sim::systems::Label"><label>1</label></plugin>"""


def kinematic_drone(name, x, y, z, yaw, w, h, seg=False):
    return f"""
    <model name="{name}">
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.6f}</pose>
      <link name="base_link">
        <gravity>false</gravity>
        <inertial><mass>1.0</mass><inertia><ixx>0.01</ixx><iyy>0.01</iyy><izz>0.01</izz></inertia></inertial>
        <visual name="body">
          <geometry><box><size>0.2 0.2 0.06</size></box></geometry>
          <material><ambient>0.1 0.1 0.8 1</ambient><diffuse>0.1 0.1 0.8 1</diffuse></material>
        </visual>{sensors_sdf(name, X_CAM["kinematic"], w, h, seg)}
      </link>
      <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
        <topic>/{name}/cmd_vel</topic>
      </plugin>{odom_sdf(name)}
    </model>"""


# X3-like quadrotor (inertia and rotor constants as in the gz-sim multicopter examples)
ROTORS = [(0.13, -0.22, "ccw", 1), (-0.13, 0.20, "ccw", 1), (0.13, 0.22, "cw", -1), (-0.13, -0.20, "cw", -1)]


def multicopter_drone(name, x, y, z, yaw, w, h, seg=False):
    links, motors, rotor_cfg = [], [], []
    for i, (rx, ry, turn, sign) in enumerate(ROTORS):
        links.append(f"""
      <link name="rotor_{i}">
        <pose>{rx} {ry} 0.023 0 0 0</pose>
        <inertial><mass>0.005</mass><inertia><ixx>9.75e-07</ixx><iyy>0.000273104</iyy><izz>0.000274004</izz></inertia></inertial>
        <visual name="v"><geometry><cylinder><radius>0.1</radius><length>0.005</length></cylinder></geometry></visual>
      </link>
      <joint name="rotor_{i}_joint" type="revolute">
        <parent>base_link</parent><child>rotor_{i}</child>
        <axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis>
      </joint>""")
        motors.append(f"""
      <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">
        <robotNamespace>{name}</robotNamespace>
        <jointName>rotor_{i}_joint</jointName>
        <linkName>rotor_{i}</linkName>
        <turningDirection>{turn}</turningDirection>
        <timeConstantUp>0.0125</timeConstantUp>
        <timeConstantDown>0.025</timeConstantDown>
        <maxRotVelocity>800.0</maxRotVelocity>
        <motorConstant>8.54858e-06</motorConstant>
        <momentConstant>0.016</momentConstant>
        <commandSubTopic>command/motor_speed</commandSubTopic>
        <motorNumber>{i}</motorNumber>
        <rotorDragCoefficient>8.06428e-05</rotorDragCoefficient>
        <rollingMomentCoefficient>1e-06</rollingMomentCoefficient>
        <motorSpeedPubTopic>motor_speed/{i}</motorSpeedPubTopic>
        <rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>
        <motorType>velocity</motorType>
      </plugin>""")
        rotor_cfg.append(f"""
          <rotor><jointName>rotor_{i}_joint</jointName><forceConstant>8.54858e-06</forceConstant>
                 <momentConstant>0.016</momentConstant><direction>{sign}</direction></rotor>""")
    return f"""
    <model name="{name}">
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.6f}</pose>
      <link name="base_link">
        <inertial><mass>1.5</mass><inertia><ixx>0.0347563</ixx><iyy>0.07</iyy><izz>0.0977</izz></inertia></inertial>
        <visual name="body">
          <geometry><box><size>0.47 0.47 0.11</size></box></geometry>
          <material><ambient>0.1 0.1 0.8 1</ambient><diffuse>0.1 0.1 0.8 1</diffuse></material>
        </visual>{sensors_sdf(name, X_CAM["multicopter"], w, h, seg)}
      </link>{"".join(links)}{"".join(motors)}
      <plugin filename="gz-sim-multicopter-control-system" name="gz::sim::systems::MulticopterVelocityControl">
        <robotNamespace>{name}</robotNamespace>
        <commandSubTopic>gazebo/command/twist</commandSubTopic>
        <enableSubTopic>enable</enableSubTopic>
        <comLinkName>base_link</comLinkName>
        <velocityGain>2.7 2.7 2.7</velocityGain>
        <attitudeGain>2 3 0.15</attitudeGain>
        <angularRateGain>0.4 0.52 0.18</angularRateGain>
        <maximumLinearAcceleration>2 2 2</maximumLinearAcceleration>
        <rotorConfiguration>{"".join(rotor_cfg)}
        </rotorConfiguration>
      </plugin>{odom_sdf(name)}
    </model>"""


def bridge_yaml(names, dynamics, world, seg=False):
    e = []

    def add(ros, gz, rt, gt, d):
        e.append(f'- ros_topic_name: "{ros}"\n  gz_topic_name: "{gz}"\n  ros_type_name: "{rt}"\n  gz_type_name: "{gt}"\n  direction: {d}\n')
    add("/clock", f"/world/{world}/clock", "rosgraph_msgs/msg/Clock", "gz.msgs.Clock", "GZ_TO_ROS")
    for n in names:
        for side, _ in CAMS:
            add(f"/{n}/depth_{side}", f"/{n}/depth_{side}", "sensor_msgs/msg/Image", "gz.msgs.Image", "GZ_TO_ROS")
            if seg:
                add(f"/{n}/seg_{side}", f"/{n}/seg_{side}/labels_map", "sensor_msgs/msg/Image", "gz.msgs.Image", "GZ_TO_ROS")
        add(f"/{n}/imu", f"/{n}/imu", "sensor_msgs/msg/Imu", "gz.msgs.IMU", "GZ_TO_ROS")
        add(f"/{n}/odometry", f"/{n}/odometry", "nav_msgs/msg/Odometry", "gz.msgs.Odometry", "GZ_TO_ROS")
        if dynamics == "kinematic":
            add(f"/{n}/cmd_vel", f"/{n}/cmd_vel", "geometry_msgs/msg/Twist", "gz.msgs.Twist", "ROS_TO_GZ")
        else:
            add(f"/{n}/cmd_vel", f"/{n}/gazebo/command/twist", "geometry_msgs/msg/Twist", "gz.msgs.Twist", "ROS_TO_GZ")
            add(f"/{n}/enable", f"/{n}/enable", "std_msgs/msg/Bool", "gz.msgs.Boolean", "ROS_TO_GZ")
    return "".join(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drones", type=int, default=5)
    ap.add_argument("--density", type=float, default=0.15, help="trees per m^2 in the band")
    ap.add_argument("--dynamics", choices=["multicopter", "kinematic"], default="multicopter")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--height", type=int, default=48)
    ap.add_argument("--alt", type=float, default=1.5)
    ap.add_argument("--world", default="forest")
    ap.add_argument("--neighbours", choices=["depth", "seg"], default="depth",
                    help="depth: odometry + depth-image check (default); seg: segmentation cameras as well")
    ap.add_argument("--formation", choices=["arrow", "line"], default="arrow",
                    help="start layout: arrow (1 leader, then pairs behind, like a fleet) or line (side by side)")
    ap.add_argument("--spacing", type=float, default=1.5, help="arrow: row distance and lateral step (m)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    r_uav = 0.25 if a.dynamics == "multicopter" else 0.1
    trees = place_trees(rng, a.density, 4.0, 34.0, 10.0, r_uav)
    names = [f"d{i}" for i in range(a.drones)]
    xy = start_positions(a.drones, a.formation, a.spacing)
    mk = multicopter_drone if a.dynamics == "multicopter" else kinematic_drone
    drones = "".join(mk(n, float(x), float(y), a.alt, 0.0, a.width, a.height, a.neighbours == "seg") for n, (x, y) in zip(names, xy))
    sdf = f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="{a.world}">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <direction>-0.5 0.1 -0.9</direction>
    </light>
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <visual name="v">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <material><ambient>0.3 0.5 0.3 1</ambient><diffuse>0.3 0.5 0.3 1</diffuse></material>
        </visual>
      </link>
    </model>{"".join(tree_sdf(i, *t) for i, t in enumerate(trees))}{drones}
  </world>
</sdf>
"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "world.sdf").write_text(sdf)
    (out / "bridge.yaml").write_text(bridge_yaml(names, a.dynamics, a.world, a.neighbours == "seg"))
    meta = {"world": a.world, "seed": a.seed, "dynamics": a.dynamics, "r_uav": r_uav, "x_cam": X_CAM[a.dynamics],
            "bl_m": 4 * r_uav, "alt": a.alt, "ctrl_dt": CTRL_DT, "phys_step": PHYS_STEP, "goal_x": 38.0, "band": [4.0, 34.0, 10.0], "density": a.density,
            "trees": trees, "drones": [{"name": n, "x": float(x), "y": float(y), "yaw": 0.0} for n, (x, y) in zip(names, xy)],
            "formation": a.formation, "spacing": a.spacing,
            "cams": [{"side": s, "yaw": y, "hfov": np.pi / 2, "width": a.width, "height": a.height} for s, y in CAMS],
            "labels": {"drone": 1, "tree": 2}, "neighbours": a.neighbours}
    (out / "forest.json").write_text(json.dumps(meta, indent=1))
    print(f"{out}: {len(trees)} trees, {a.drones} {a.dynamics} drones")


if __name__ == "__main__":
    main()

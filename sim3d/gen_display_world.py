"""Display-only Gazebo world for figures: the same forest and fleet start as a benchmark world, drawn to look real.

Trees keep their exact positions and trunk radii (the only geometry the simulated runs use: at 1.5 m flight
altitude the UAVs and depth cameras only meet trunks); for the picture each trunk gets a bark-coloured
cylinder up to 3.5-4.5 m and a leafy crown of three overlapping ellipsoids above the flight altitude.
The five UAVs are drawn at true size (r_uav 0.1 m, about 0.3 m across rotors) as quadrotors: body, four
arms, four rotor discs, with orange front arms showing the heading. Crowns are see-through so the UAVs show from above.
The UAVs float (no gravity) and are moved by sim3d/replay_display.py along a logged Gazebo run. No
sensors, so nothing in this world is used for any result.

  envs/core/Scripts/python.exe sim3d/gen_display_world.py --src sim3d/worlds/forest_s2_kin --out sim3d/worlds/display_s2
  (then, with no GPU job running)  wsl -e bash -lc 'cd "/path/to/CONFLY" && gz sim sim3d/worlds/display_s2/world.sdf'
"""
import argparse
import json
import math
import random
import re
from pathlib import Path

BARK = "0.30 0.21 0.13 1"
LEAF = ["0.16 0.36 0.14 1", "0.20 0.42 0.16 1", "0.13 0.31 0.12 1"]
CROWN_ALPHA = 0.7                         # transparency of the leaf crowns (0 opaque, 1 invisible)


def tree(i, x, y, r, rng, a_crowns=3):
    h = rng.uniform(3.5, 4.5)            # trunk top, above the 1.5 m flight altitude
    crown = rng.uniform(0.7, 1.0) + 2 * r
    parts = [f"""        <visual name="trunk">
          <pose>0 0 {h / 2:.3f} 0 0 0</pose>
          <geometry><cylinder><radius>{r:.3f}</radius><length>{h:.3f}</length></cylinder></geometry>
          <material><ambient>{BARK}</ambient><diffuse>{BARK}</diffuse></material>
        </visual>"""]
    for k, (dx, dy, dz, s) in enumerate([(0, 0, 0.6, 1.0), (0.35, -0.2, 1.3, 0.8), (-0.3, 0.25, 1.1, 0.75)][:a_crowns]):
        c = LEAF[(i + k) % 3]
        a = crown * s
        parts.append(f"""        <visual name="crown{k}">
          <pose>{dx * crown:.3f} {dy * crown:.3f} {h + dz * crown:.3f} 0 0 {rng.uniform(0, math.pi):.3f}</pose>
          <geometry><ellipsoid><radii>{a:.3f} {a * 0.9:.3f} {a * 1.15:.3f}</radii></ellipsoid></geometry>
          <material><ambient>{c}</ambient><diffuse>{c}</diffuse></material>
          <transparency>{CROWN_ALPHA}</transparency>
          <cast_shadows>false</cast_shadows>
        </visual>""")
    return f"""    <model name="tree_{i}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} 0 0 0 0</pose>
      <link name="link">
{chr(10).join(parts)}
      </link>
    </model>"""


def quad(name, x, y, z, yaw, r_uav, scale=1.0):
    s = r_uav / 0.1 * scale                     # 0.1 m UAV radius -> arms 0.1 m, rotors 0.045 m
    arm, rot, body = 0.10 * s, 0.045 * s, 0.07 * s
    vis = [f"""        <visual name="body">
          <geometry><box><size>{body:.3f} {body * 0.8:.3f} {0.035 * s:.3f}</size></box></geometry>
          <material><ambient>0.85 0.10 0.10 1</ambient><diffuse>0.85 0.10 0.10 1</diffuse></material>
        </visual>"""]
    for k, ang in enumerate((45, -45, 135, -135)):
        a = math.radians(ang)
        cx, cy = arm * math.cos(a), arm * math.sin(a)
        col = "0.95 0.45 0.05 1" if abs(ang) == 45 else "0.85 0.85 0.85 1"   # orange = front
        vis.append(f"""        <visual name="arm{k}">
          <pose>{cx / 2:.4f} {cy / 2:.4f} 0 0 0 {a:.4f}</pose>
          <geometry><box><size>{arm:.4f} {0.012 * s:.4f} {0.01 * s:.4f}</size></box></geometry>
          <material><ambient>{col}</ambient><diffuse>{col}</diffuse></material>
        </visual>
        <visual name="motor{k}">
          <pose>{cx:.4f} {cy:.4f} {0.01 * s:.4f} 0 0 0</pose>
          <geometry><cylinder><radius>{0.012 * s:.4f}</radius><length>{0.02 * s:.4f}</length></cylinder></geometry>
          <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material>
        </visual>
        <visual name="rotor{k}">
          <pose>{cx:.4f} {cy:.4f} {0.022 * s:.4f} 0 0 0</pose>
          <geometry><cylinder><radius>{rot:.4f}</radius><length>{0.003 * s:.4f}</length></cylinder></geometry>
          <material><ambient>0.2 0.2 0.25 0.6</ambient><diffuse>0.2 0.2 0.25 0.6</diffuse></material>
        </visual>""")
    return f"""    <model name="{name}">
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>
      <link name="base_link">
        <gravity>false</gravity>
        <inertial><mass>0.5</mass></inertial>
{chr(10).join(vis)}
      </link>
    </model>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="sim3d/worlds/forest_s2_kin")
    ap.add_argument("--out", default="sim3d/worlds/display_s2")
    ap.add_argument("--crowns", type=int, default=3, help="leaf ellipsoids per tree (1 renders faster)")
    ap.add_argument("--uav_scale", type=float, default=1.0, help="draw UAVs this many times true size (display only)")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    meta = json.loads((src / "forest.json").read_text())
    sdf = (src / "world.sdf").read_text()
    poses = re.findall(r'<model name="(d\d+)">\s*<pose>([^<]+)</pose>', sdf)
    rng = random.Random(meta.get("seed", 0))
    trees = "\n".join(tree(i, x, y, r, rng, a.crowns) for i, (x, y, r) in enumerate(meta["trees"]))
    uavs = []
    for n, p in poses:
        v = [float(t) for t in p.split()]
        uavs.append(quad(n, v[0], v[1], v[2], v[5], meta["r_uav"], a.uav_scale))
    uavs = "\n".join(uavs)
    world = f"""<?xml version="1.0"?>
<!-- Display-only world generated by sim3d/gen_display_world.py from {src.as_posix()}; not used for any result. -->
<sdf version="1.9">
  <world name="display">
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <scene>
      <ambient>0.55 0.55 0.55 1</ambient>
      <background>0.70 0.82 0.95 1</background>
      <shadows>true</shadows>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 20 0 0 0</pose>
      <diffuse>0.95 0.92 0.85 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.4 0.3 -0.85</direction>
    </light>
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <visual name="v">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <material><ambient>0.33 0.45 0.22 1</ambient><diffuse>0.33 0.45 0.22 1</diffuse></material>
        </visual>
      </link>
    </model>
{trees}
{uavs}
  </world>
</sdf>
"""
    out.mkdir(parents=True, exist_ok=True)
    (out / "world.sdf").write_text(world)
    print(f"{len(meta['trees'])} trees, {len(poses)} UAVs -> {out / 'world.sdf'}")


if __name__ == "__main__":
    main()

"""Snapshot world for the project figures: a logged fleet run frozen at one moment, seen by two Gazebo cameras.

Takes a forest world (sim3d/gen_world.py) and a logged run (results/t4/g4_<tag>.npz) and writes a copy of
the world in which
  - the drones keep their body visuals but lose their sensors and plugins (nothing is simulated),
    and sit at their logged positions and headings at time --t;
  - each drone's path up to --t is drawn as small flat discs on the ground, one colour per drone;
  - two static RGB cameras save PNG frames: a chase view behind and above the fleet, and a top view.
The world is named "snapshot" and is meant to run in its own gz partition (sim3d/gz_snapshot.sh), so it
cannot collide with a benchmark run. Rendering only; the drones and trees are exactly as in the run.

  envs/core/Scripts/python.exe -I sim3d/gz_snapshot.py --world_dir sim3d/worlds/forest_s0_kin \
      --run results/t4/g4_forest_s0_kin_reflex.npz --t 39.6 --out sim3d/worlds/snapshot_s0
"""
import argparse
import math
import re
from pathlib import Path

import numpy as np

COLOURS = [(0.85, 0.15, 0.15), (0.95, 0.6, 0.1), (0.15, 0.55, 0.9), (0.6, 0.2, 0.8), (0.1, 0.7, 0.3)]


def camera_model(name, pose, w, h, hfov, save_dir):
    x, y, z, roll, pitch, yaw = pose
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {z:.3f} {roll:.4f} {pitch:.4f} {yaw:.4f}</pose>
      <link name="link">
        <sensor name="cam" type="camera">
          <update_rate>2</update_rate>
          <always_on>1</always_on>
          <camera>
            <horizontal_fov>{hfov:.4f}</horizontal_fov>
            <image><width>{w}</width><height>{h}</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>200</far></clip>
            <save enabled="true"><path>{save_dir}</path></save>
          </camera>
        </sensor>
      </link>
    </model>
"""


def trail_model(i, pts, rgb):
    r, g, b = rgb
    vis = "".join(
        f"""        <visual name="p{k}">
          <pose>{x:.3f} {y:.3f} 0.01 0 0 0</pose>
          <geometry><cylinder><radius>0.09</radius><length>0.01</length></cylinder></geometry>
          <material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse><emissive>{r*0.5:.2f} {g*0.5:.2f} {b*0.5:.2f} 1</emissive></material>
        </visual>
""" for k, (x, y) in enumerate(pts))
    return f"""    <model name="trail_{i}">
      <static>true</static>
      <link name="link">
{vis}      </link>
    </model>
"""


def strip_drone(block, x, y, z, yaw, rgb):
    """Keep the drone's body visual only, at the logged pose, recoloured to match its trail."""
    body = re.search(r'<visual name="body">.*?</visual>', block, re.S).group(0)
    r, g, b = rgb
    body = re.sub(r"<material>.*?</material>",
                  f"<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material>", body, flags=re.S)
    name = re.search(r'<model name="([^"]+)"', block).group(1)
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.5f}</pose>
      <link name="base_link">
        {body}
      </link>
    </model>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world_dir", required=True)
    ap.add_argument("--run", required=True, help="results/t4/g4_<tag>.npz")
    ap.add_argument("--t", type=float, default=39.6, help="moment to freeze (s, run time)")
    ap.add_argument("--trail_dt", type=float, default=0.5, help="one path disc every this many seconds")
    ap.add_argument("--out", required=True, help="output world directory")
    ap.add_argument("--save_root", default="/tmp/gz_snapshot", help="where the cameras write PNGs (inside WSL)")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    a = ap.parse_args()

    z = np.load(a.run, allow_pickle=False)
    t, pos, yaw = z["t"], z["pos"], z["yaw"]
    i = int(np.argmin(np.abs(t - a.t)))
    B = pos.shape[1]
    sdf = (Path(a.world_dir) / "world.sdf").read_text(encoding="utf-8")
    sdf = sdf.replace('<world name="forest">', '<world name="snapshot">')
    sdf = sdf.replace("<cast_shadows>false</cast_shadows>", "<cast_shadows>true</cast_shadows>")
    sdf = sdf.replace("</physics>", "</physics>\n    <scene><ambient>0.55 0.55 0.55 1</ambient>"
                                    "<background>0.75 0.85 0.95 1</background><shadows>true</shadows></scene>", 1)
    for d in range(B):
        m = re.search(rf'    <model name="d{d}">.*?\n    </model>\n', sdf, re.S)
        sdf = sdf[:m.start()] + strip_drone(m.group(0), *pos[i, d], yaw[i, d], COLOURS[d % len(COLOURS)]) + sdf[m.end():]
    step = max(1, int(round(a.trail_dt / float(np.median(np.diff(t))))))
    extra = "".join(trail_model(d, pos[:i:step, d, :2], COLOURS[d % len(COLOURS)]) for d in range(B))
    cx, cy = pos[i, :, 0].mean(), pos[i, :, 1].mean()
    hdg = float(np.median(yaw[i]))                                     # fleet heading at the moment
    back, up = 7.0, 4.0
    chase = (cx - back * math.cos(hdg), cy - back * math.sin(hdg), up, 0.0, math.atan2(up - 1.5, back + 2.0), hdg)
    extra += camera_model("snap_chase", chase, a.width, a.height, math.radians(75), f"{a.save_root}/chase")
    top = (cx - 2.0, cy, 38.0, 0.0, math.pi / 2, 0.0)                  # looking straight down, x to the right
    extra += camera_model("snap_top", top, a.width, a.height, math.radians(70), f"{a.save_root}/top")
    sdf = sdf.replace("  </world>", extra + "  </world>")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "world.sdf").write_text(sdf, encoding="utf-8", newline="\n")
    print(f"t = {t[i]:.2f} s (tick {i}); fleet centre ({cx:.1f}, {cy:.1f}); {B} drones; "
          f"{pos[:i:step].shape[0]} path discs per drone -> {out / 'world.sdf'}")


if __name__ == "__main__":
    main()

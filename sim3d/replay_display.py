"""Replay a logged Gazebo fleet run in the display world (sim3d/gen_display_world.py), for screenshots.

Moves the five display UAVs along the logged positions and headings (results/t4/g4_<world>_<kind>.npz,
the same file as the path figure) on the simulation clock, so Gazebo's play/pause and reset control it
(--wall: wall clock instead), and loops. Runs in WSL with the
display world open (same GZ_PARTITION):

  wsl -e bash -lc 'cd "/path/to/CONFLY" && export GZ_PARTITION=viewer && python3 sim3d/replay_display.py \
      --npz results/t4/g4_forest_s2_kin_brain_sacc_lg0.1.npz --speed 1'

Use --hold <t> to freeze the fleet at time t (s) for a still.
"""
import argparse
import math
import time

import numpy as np
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="results/t4/g4_forest_s2_kin_brain_sacc_lg0.1.npz")
    ap.add_argument("--world", default="display")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--hold", type=float, default=None, help="freeze at this run time (s) instead of playing")
    ap.add_argument("--loops", type=int, default=100)
    ap.add_argument("--wall", action="store_true", help="play on the wall clock instead of the simulation clock")
    a = ap.parse_args()
    z = np.load(a.npz)
    t, pos, yaw = z["t"] - z["t"][0], z["pos"], z["yaw"]
    node = Node()
    srv = f"/world/{a.world}/set_pose_vector"

    def put(k):
        msg = Pose_V()
        for i in range(pos.shape[1]):
            p = msg.pose.add()
            p.name = f"d{i}"
            p.position.x, p.position.y, p.position.z = map(float, pos[k, i])
            p.orientation.z, p.orientation.w = math.sin(yaw[k, i] / 2), math.cos(yaw[k, i] / 2)
        node.request(srv, msg, Pose_V, Boolean, 1000)

    if a.hold is not None:
        put(int(np.searchsorted(t, a.hold)))
        print(f"holding at t={a.hold} s")
        return
    if a.wall:
        for _ in range(a.loops):
            t0 = time.time()
            while (now := (time.time() - t0) * a.speed) <= t[-1]:
                put(min(int(np.searchsorted(t, now)), len(t) - 1))
                time.sleep(1 / a.fps)
            time.sleep(2)
        return
    # Follow the simulation clock: Gazebo's play/pause button pauses the fleet, reset restarts it.
    clock = {"t": 0.0}
    node.subscribe(Clock, f"/world/{a.world}/clock",
                   lambda m: clock.update(t=m.sim.sec + m.sim.nsec * 1e-9))
    period, last = t[-1] + 2.0, -1
    while True:
        k = min(int(np.searchsorted(t, (clock["t"] * a.speed) % period)), len(t) - 1)
        if k != last:
            put(k)
            last = k
        time.sleep(1 / a.fps)

if __name__ == "__main__":
    main()

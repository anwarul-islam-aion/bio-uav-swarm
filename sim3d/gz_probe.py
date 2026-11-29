"""T4 first-run checks without ROS: talks to Gazebo directly through gz-transport (WSL).

Answers items of the first-run list in docs/GAZEBO_SETUP.md before any controller is involved:
  1 depth convention   measured depth vs ray-cast planar depth and ray range from forest.json
  2 segmentation       label values and channels of labels_map
  3 kinematic body     a constant forward + yaw command must give a circle (body-frame velocity)
  5 timing             per 9 ms tick: did every sensor deliver a new frame, and how fast (wall time)
  6 own body           nearest depth in the drone's own cameras (its body or rotors would show at < 0.5 m);
                       with segmentation, also the drone label (1) with no other drone in the world
  4 multicopter        hover drift, forward speed, and tracking of a 360 deg/s, 150 ms saccade command
Start Gazebo first (paused), then run this; sim3d/gz_probe.sh does both.

  python3 sim3d/gz_probe.py --world_dir sim3d/worlds/forest_s0_n1_kin
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.image_pb2 import Image
from gz.msgs10.imu_pb2 import IMU
from gz.msgs10.odometry_pb2 import Odometry
from gz.msgs10.twist_pb2 import Twist
from gz.msgs10.world_control_pb2 import WorldControl
from gz.transport13 import Node

sys.path.insert(0, str(Path(__file__).resolve().parent))
from looming3d import Cam  # noqa: E402


STEPPER = """
import sys
from gz.transport13 import Node
from gz.msgs10.world_control_pb2 import WorldControl
from gz.msgs10.boolean_pb2 import Boolean
node, world = Node(), sys.argv[1]
for line in sys.stdin:
    r = WorldControl(); r.pause = True; r.multi_step = int(line)
    ok, _ = node.request(f"/world/{world}/control", r, WorldControl, Boolean, 2000)
    print(int(ok), flush=True)
"""


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9


class Probe:
    def __init__(self, meta, drone, seg=True):
        self.node = Node()
        self.world, self.d = meta["world"], drone
        self.last = {}                                   # topic -> (sim stamp, msg)
        self.clock = 0.0
        self.node.subscribe(Clock, f"/world/{self.world}/clock", self.on_clock)
        self.topics = []
        for c in meta["cams"]:
            s = c["side"]
            self.sub(Image, f"/{drone}/depth_{s}")
            if seg:
                self.sub(Image, f"/{drone}/seg_{s}/labels_map")
        self.sub(IMU, f"/{drone}/imu")
        self.sub(Odometry, f"/{drone}/odometry")
        if meta["dynamics"] == "kinematic":
            self.pub = self.node.advertise(f"/{drone}/cmd_vel", Twist)
        else:
            self.pub = self.node.advertise(f"/{drone}/gazebo/command/twist", Twist)
            self.en = self.node.advertise(f"/{drone}/enable", Boolean)

    def on_clock(self, m):
        self.clock = m.sim.sec + m.sim.nsec * 1e-9

    def now(self):
        """Sim time from the odometry stamp (every physics step); the clock topic is throttled."""
        o = self.last.get(f"/{self.d}/odometry")
        return max(self.clock, o[0]) if o else self.clock

    def sub(self, typ, topic):
        self.topics.append(topic)
        self.node.subscribe(typ, topic, lambda m, t=topic: self.last.__setitem__(t, (stamp(m), m)))

    def step(self, n):
        """Step requests go through a helper process: a gz-transport Python node that also has subscriptions
        can hold the reply until its timeout (callbacks waiting for the GIL), so stepping lives elsewhere.
        g_bridge.py is not affected: its sensors come through ROS and its gz node only steps."""
        if not hasattr(self, "helper"):
            self.helper = subprocess.Popen([sys.executable, "-u", "-c", STEPPER, self.world], stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, text=True)
        self.helper.stdin.write(f"{n}\n")
        self.helper.stdin.flush()
        return self.helper.stdout.readline().strip() == "1"

    def tick(self, n, t_new, timeout=2.0):
        """Step n physics steps; wait until the clock and every topic have a frame stamped >= t_new - half a tick."""
        prev = {t: self.last.get(t, (-1, None))[0] for t in self.topics}
        t0 = time.perf_counter()
        ok = self.step(n)
        lat = {}
        while time.perf_counter() - t0 < timeout:
            for t in self.topics:
                if t not in lat and self.last.get(t, (-1, None))[0] > prev[t]:
                    lat[t] = time.perf_counter() - t0
            if len(lat) == len(self.topics) and self.now() >= t_new - 1e-4:
                break
            time.sleep(0.0005)
        return ok, lat, time.perf_counter() - t0


def img(msg):
    """gz Image -> numpy (float32 for depth, uint8 H x W x C otherwise)."""
    h, w = msg.height, msg.width
    raw = np.frombuffer(msg.data, np.uint8)
    if len(raw) == h * w * 4 and msg.pixel_format_type in (13, 14):          # R_FLOAT32 / L_FLOAT32 in gz-msgs10
        return np.frombuffer(msg.data, np.float32).reshape(h, w)
    ch = max(1, msg.step // w) if msg.step else len(raw) // (h * w)
    return raw.reshape(h, -1)[:, :w * ch].reshape(h, w, ch)


def raycast(p, phi, trees, far):
    """Range from p (x, y) along azimuth phi to the nearest vertical tree cylinder; inf if none within far."""
    dx, dy = math.cos(phi), math.sin(phi)
    best = math.inf
    for tx, ty, r in trees:
        ox, oy = tx - p[0], ty - p[1]
        b = ox * dx + oy * dy
        c = ox * ox + oy * oy - r * r
        disc = b * b - c
        if disc >= 0 and b > 0:
            s = b - math.sqrt(disc)
            if 0 < s < best:
                best = s
    return best if best <= far else math.inf


def multicopter_test(P, meta, d, n_phys, timeout):
    """Hover 3 s, fly forward 0.5 m/s for 3 s, then a 150 ms yaw saccade at 2 pi rad/s and 1 s of recovery."""
    dt = meta["ctrl_dt"]
    rows = []                                              # phase, t, x, y, z, yaw, yaw rate, min depth

    def run(phase, secs, vx=0.0, wz=0.0, vz_hold=True):
        for _ in range(int(round(secs / dt))):
            o = P.last[f"/{d}/odometry"][1]
            tw = Twist()
            tw.linear.x = vx
            tw.linear.z = (meta["alt"] - o.pose.position.z) if vz_hold else 0.0
            tw.angular.z = wz
            P.pub.publish(tw)
            P.tick(n_phys, P.now() + dt, timeout)
            o = P.last[f"/{d}/odometry"][1]
            q = o.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            md = min(float(np.nanmin(np.where(np.isfinite(D := img(P.last[f"/{d}/depth_{c['side']}"][1])), D, np.nan)))
                     for c in meta["cams"])
            rows.append((phase, P.now(), o.pose.position.x, o.pose.position.y, o.pose.position.z, yaw, o.twist.angular.z, md))

    run("hover", 3.0)
    run("forward", 3.0, vx=0.5)
    run("saccade", 0.15, vx=0.5, wz=2 * math.pi)
    run("recover", 1.0, vx=0.5)
    R = np.array([r[1:] for r in rows], float)
    ph = np.array([r[0] for r in rows])
    h, f, sc, rc = (ph == "hover"), (ph == "forward"), (ph == "saccade"), (ph == "recover")
    hl = h & (R[:, 0] > R[h, 0][0] + 1.0)                  # last 2 s of the hover
    fl = f & (R[:, 0] > R[f, 0][0] + 1.5)                  # last 1.5 s forward
    yaw_unwrapped = np.unwrap(R[:, 4])
    i0 = np.flatnonzero(sc)[0]
    i1 = np.flatnonzero(rc)[-1]
    return {"hover_z_mean": float(R[hl, 3].mean()), "hover_z_sd": float(R[hl, 3].std()),
            "hover_xy_drift_m": float(np.hypot(*(R[hl, 1:3][-1] - R[hl, 1:3][0]))),
            "forward_speed": float(np.hypot(*(R[fl, 1:3][-1] - R[fl, 1:3][0])) / (R[fl, 0][-1] - R[fl, 0][0])),
            "forward_z_range": float(np.ptp(R[f, 3])),
            "saccade_cmd_rad_s": 2 * math.pi, "saccade_peak_rate": float(np.abs(R[i0:i1 + 1, 5]).max()),
            "saccade_turn_deg_by_end_of_cmd": float(np.degrees(yaw_unwrapped[np.flatnonzero(sc)[-1]] - yaw_unwrapped[i0 - 1])),
            "saccade_turn_deg_total": float(np.degrees(yaw_unwrapped[i1] - yaw_unwrapped[i0 - 1])),
            "saccade_cmd_turn_deg": 54.0,
            "min_depth_seen_m": float(np.nanmin(R[:, 6])),
            "rate_trace": [round(float(x), 2) for x in R[i0 - 2:i0 + 60:3, 5]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world_dir", required=True)
    ap.add_argument("--ticks", type=int, default=60)
    ap.add_argument("--circle_s", type=float, default=2 * math.pi, help="seconds of the kinematic circle test (0 = skip)")
    ap.add_argument("--no_seg", action="store_true", help="world without segmentation cameras")
    ap.add_argument("--tick_timeout", type=float, default=2.0)
    ap.add_argument("--out", default="results/t4/gz_probe.json")
    a = ap.parse_args()
    meta = json.loads((Path(a.world_dir) / "forest.json").read_text())
    d = meta["drones"][0]["name"]
    n_phys = int(round(meta["ctrl_dt"] / meta["phys_step"]))
    P = Probe(meta, d, seg=not a.no_seg and meta.get("neighbours", "seg") == "seg")
    rep = {"world_dir": a.world_dir, "drone": d}

    t_wait = time.time()                                  # gz up and publishing the clock
    while P.clock == 0.0 and time.time() - t_wait < 20:
        P.step(1)
        time.sleep(0.2)
    rep["clock_seen"] = P.clock > 0
    if meta["dynamics"] != "kinematic":
        for _ in range(5):
            m = Boolean(); m.data = True
            P.en.publish(m)
            time.sleep(0.05)
    print(f"clock {P.clock:.3f} s after {time.time() - t_wait:.1f} s; frames so far: {sorted(P.last)}", flush=True)

    # 5 timing: hover in place (zero command) for a number of ticks
    lats, walls, fresh = [], [], []
    for k in range(a.ticks):
        P.pub.publish(Twist())
        ok, lat, wall = P.tick(n_phys, P.now() + meta["ctrl_dt"], a.tick_timeout)
        lats.append(lat)
        walls.append(wall)
        fresh.append(len(lat) == len(P.topics))
        if k < 3 or k % 10 == 0:
            print(f"tick {k}: step ok {ok}, sim {P.now():.3f}, wall {1e3 * wall:.0f} ms, new frames "
                  + ", ".join(f"{t.split('/')[-1] if 'labels' not in t else t.split('/')[-2]}:{1e3 * v:.0f}" for t, v in lat.items())
                  + (f"; MISSING {[t for t in P.topics if t not in lat]}" if len(lat) < len(P.topics) else ""), flush=True)
    missing = {t: int(sum(t not in l for l in lats[5:])) for t in P.topics}
    rep["timing"] = {"ticks": a.ticks, "all_fresh_frac": float(np.mean(fresh[5:])), "missing_after_warmup": missing,
                     "wall_per_tick_ms_median": 1e3 * float(np.median(walls[5:])),
                     "sim_time": P.now(), "clock_topic": P.clock}
    rep["frames_seen"] = {t: t in P.last for t in P.topics}

    # 1 depth convention, 2 labels, 6 own body: from the frames at the start pose (drone at rest)
    trees = meta["trees"]
    p0 = (meta["drones"][0]["x"], meta["drones"][0]["y"])
    od = P.last.get(f"/{d}/odometry")
    if od:
        pos = od[1].pose.position
        rep["odom_start"] = [pos.x, pos.y, pos.z]
        p0 = (pos.x, pos.y)
    depth, seg = {}, {}
    for c in meta["cams"]:
        s = c["side"]
        cam = Cam(c["yaw"], c["hfov"], c["width"], c["height"])
        pc = (p0[0] + meta["x_cam"], p0[1])
        dm = P.last.get(f"/{d}/depth_{s}")
        sm = P.last.get(f"/{d}/seg_{s}/labels_map")
        if dm:
            D = img(dm[1])
            mid = D[D.shape[0] // 2 - 2: D.shape[0] // 2 + 2].mean(0)
            rows = []
            for j in range(cam.W):
                rng = raycast(pc, cam.phi[j], trees, 10.0)
                if math.isfinite(rng) and math.isfinite(mid[j]) and mid[j] > 0:
                    rows.append((mid[j], rng * math.cos(cam.alpha[j]), rng))
            r = np.array(rows) if rows else np.zeros((0, 3))
            depth[s] = {"pixel_format": int(dm[1].pixel_format_type), "shape": list(D.shape),
                        "finite_frac": float(np.isfinite(D).mean()),
                        "columns_on_trees": len(rows),
                        "median_meas_over_planar": float(np.median(r[:, 0] / r[:, 1])) if len(r) else None,
                        "median_meas_over_range": float(np.median(r[:, 0] / r[:, 2])) if len(r) else None,
                        "min_depth": float(np.nanmin(np.where(np.isfinite(D), D, np.nan)))}
        if sm:
            S = img(sm[1])
            seg[s] = {"pixel_format": int(sm[1].pixel_format_type), "shape": list(S.shape),
                      "values_per_channel": [sorted(int(v) for v in np.unique(S[..., k]))[:12] for k in range(S.shape[-1])],
                      "frac_label_tree": float((S[..., 0] == meta["labels"]["tree"]).mean()),
                      "frac_label_drone": float((S[..., 0] == meta["labels"]["drone"]).mean())}
            if dm:
                own = (S[..., 0] == meta["labels"]["drone"])
                seg[s]["drone_label_depth_median"] = float(np.median(D[own])) if own.any() else None
    rep["depth"], rep["seg"] = depth, seg

    # 3 kinematic body: forward 0.5 m/s, yaw 1 rad/s for 2*pi s -> one full circle of radius 0.5 m
    if meta["dynamics"] == "kinematic" and od and a.circle_s > 0:
        tw = Twist()
        tw.linear.x, tw.angular.z = 0.5, 1.0
        xs = []
        n_ticks = int(round(a.circle_s / meta["ctrl_dt"]))
        for k in range(n_ticks):
            P.pub.publish(tw)
            ok, lat, wall = P.tick(n_phys, P.now() + meta["ctrl_dt"], a.tick_timeout)
            o = P.last[f"/{d}/odometry"][1].pose
            if k % 25 == 0:
                print(f"circle {k}/{n_ticks}: sim {P.now():.3f}, wall {1e3 * wall:.0f} ms, fresh {len(lat)}/{len(P.topics)}, "
                      f"pos {o.position.x:.3f} {o.position.y:.3f}", flush=True)
            xs.append((o.position.x, o.position.y, o.position.z))
        xs = np.array(xs)
        P.pub.publish(Twist())
        c = xs.mean(0)
        rad = np.hypot(xs[:, 0] - c[0], xs[:, 1] - c[1])
        rep["kinematic_circle"] = {"expected_radius": 0.5, "radius_mean": float(rad.mean()), "radius_sd": float(rad.std()),
                                   "end_minus_start": float(np.hypot(*(xs[-1, :2] - xs[0, :2]))),
                                   "path_length": float(np.sum(np.hypot(*np.diff(xs[:, :2], axis=0).T))),
                                   "expected_path": float(0.5 * a.circle_s), "z_range": float(np.ptp(xs[:, 2]))}

    if meta["dynamics"] != "kinematic" and od:
        rep["multicopter"] = multicopter_test(P, meta, d, n_phys, a.tick_timeout)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

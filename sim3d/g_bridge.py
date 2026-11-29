"""T4 / G3: ROS 2 node (WSL, Ubuntu 22.04, ROS 2 Humble + Gazebo Harmonic) that flies the drones of a
gen_world.py forest with a controller served by brain_server.py on the Windows GPU.

Lockstep loop, one control tick (9 ms sim time) at a time, the world paused in between:
  1. from the newest images / IMU / odometry of every drone (ros_gz_bridge topics):
       loom_L, loom_R  LoomEstimator on the two depth cameras + gyro (looming3d.py, calibrated gain)
       omega           IMU yaw rate
       nb_d, nb_b      other drones: from odometry, kept if in view and confirmed by the depth image
                       (world neighbours "depth", default), or from the segmentation cameras ("seg")
       heading_err     goal heading (+x) minus compass yaw (odometry orientation; compass stand-in)
     Positions from odometry are logged for scoring only; no controller sees them.
  2. one request to the server -> yaw-rate command and speed factor per drone
  3. publish body-frame Twists: forward v * speed factor, vertical k_z (alt - z) (altimeter stand-in), yaw
  4. step the world by ctrl_dt / phys_step physics steps (gz-transport WorldControl multi_step; CLI fallback)
  5. wait until the sim time has reached the new time and every sensor has delivered a newer frame. Sim time
     is the oldest odometry stamp (odometry is published every physics step); Gazebo throttles its clock
     topic, which lagged behind by up to a second in the 2026-11-20 probe (sim3d/gz_probe.py). A sensor
     whose rate does not divide the tick may skip one: after --grace seconds of wall time the tick goes on
     with its last frame (counted in stale_ticks). The run aborts after --max_stale such ticks in a row.
Stops when every drone has crossed goal_x or after --T seconds. Writes results/t4/g4_<tag>.npz + .json.

  python3 sim3d/g_bridge.py --world_dir sim3d/worlds/forest_s0 --tag forest_s0_brain --server 127.0.0.1:5555
"""
import argparse
import json
import math
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Bool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from looming3d import Cam, LoomEstimator, neighbours, neighbours_depth  # noqa: E402


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def img_array(msg):
    """sensor_msgs/Image -> numpy (H, W) (32FC1 depth, or the first channel of an 8-bit label map)."""
    h, w = msg.height, msg.width
    if msg.encoding in ("32FC1",):
        a = np.frombuffer(bytes(msg.data), np.float32).reshape(h, msg.step // 4)[:, :w]
    else:
        ch = {"mono8": 1, "8UC1": 1, "rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(msg.encoding, 1)
        a = np.frombuffer(bytes(msg.data), np.uint8).reshape(h, msg.step)[:, :w * ch].reshape(h, w, ch)[..., 0]
    return a.astype(np.float32) if msg.encoding == "32FC1" else a


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Stepper:
    def __init__(self, world, mode):
        self.world, self.mode = world, mode
        if mode == "gzpy":
            from gz.msgs10.boolean_pb2 import Boolean
            from gz.msgs10.world_control_pb2 import WorldControl
            from gz.transport13 import Node as GzNode
            self.node, self.WC, self.Bool = GzNode(), WorldControl, Boolean

    def step(self, n):
        if self.mode == "gzpy":
            req = self.WC()
            req.pause = True
            req.multi_step = n
            ok, _ = self.node.request(f"/world/{self.world}/control", req, self.WC, self.Bool, 2000)
            return ok
        r = subprocess.run(["gz", "service", "-s", f"/world/{self.world}/control", "--reqtype", "gz.msgs.WorldControl",
                            "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", f"pause: true, multi_step: {n}"],
                           capture_output=True, text=True)
        return r.returncode == 0


class Bridge(Node):
    def __init__(self, meta, names):
        super().__init__("bio_swarm_bridge")
        self.names = names
        self.use_seg = meta.get("neighbours", "seg") == "seg"           # worlds written before 2026-11-20: seg
        q = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)
        self.clock = 0.0
        self.depth = {n: {} for n in names}
        self.seg = {n: {} for n in names}
        self.imu = {n: None for n in names}
        self.odom = {n: None for n in names}
        self.create_subscription(Clock, "/clock", self.on_clock, q)
        for n in names:
            for c in meta["cams"]:
                s = c["side"]
                self.create_subscription(Image, f"/{n}/depth_{s}", lambda m, n=n, s=s: self.depth[n].__setitem__(s, m), q)
                if self.use_seg:
                    self.create_subscription(Image, f"/{n}/seg_{s}", lambda m, n=n, s=s: self.seg[n].__setitem__(s, m), q)
            self.create_subscription(Imu, f"/{n}/imu", lambda m, n=n: self.imu.__setitem__(n, m), q)
            self.create_subscription(Odometry, f"/{n}/odometry", lambda m, n=n: self.odom.__setitem__(n, m), q)
        self.cmd_pub = {n: self.create_publisher(Twist, f"/{n}/cmd_vel", q) for n in names}
        self.en_pub = {n: self.create_publisher(Bool, f"/{n}/enable", q) for n in names}

    def on_clock(self, m):
        self.clock = m.clock.sec + m.clock.nanosec * 1e-9

    def stamps(self, sides):
        """Stamp of the newest message of every sensor (None if nothing has arrived yet)."""
        out = {}
        for n in self.names:
            for s in sides:
                d, g = self.depth[n].get(s), self.seg[n].get(s)
                out[(n, "depth", s)] = None if d is None else stamp(d)
                if self.use_seg:
                    out[(n, "seg", s)] = None if g is None else stamp(g)
            out[(n, "imu")] = None if self.imu[n] is None else stamp(self.imu[n])
            out[(n, "odom")] = None if self.odom[n] is None else stamp(self.odom[n])
        return out

    def sim_now(self):
        """Sim time: the oldest odometry stamp once every drone has one (published every physics step), else
        the clock topic."""
        od = [self.odom[n] for n in self.names]
        if all(o is not None for o in od):
            return max(self.clock, min(stamp(o) for o in od))
        return self.clock

    def wait(self, t, prev, sides, grace, timeout):
        """Spin until the clock has reached t and every sensor has a frame newer than in `prev` (the stamps
        before the step). Returns 0 if all are fresh, the number of sensors still on their old frame if the
        grace time ran out, and -1 on a timeout (clock not reached, or a sensor that never delivered)."""
        t0, t_clock = time.time(), None
        while True:
            rclpy.spin_once(self, timeout_sec=0.002)
            cur = self.stamps(sides)
            missing = any(v is None for v in cur.values())
            old = sum(1 for k, v in cur.items() if v is None or (prev.get(k) is not None and v <= prev[k]))
            now = self.sim_now()
            if now >= t - 1e-6:
                if old == 0:
                    return 0
                t_clock = t_clock or time.time()
                if not missing and time.time() - t_clock > grace:
                    return old
            if time.time() - t0 > timeout:
                return -1 if (missing or self.sim_now() < t - 1e-6) else old


class Server:
    def __init__(self, addr):
        host, port = addr.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=600)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = self.sock.makefile("rwb")

    def call(self, m):
        self.f.write((json.dumps(m) + "\n").encode()); self.f.flush()
        return json.loads(self.f.readline())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world_dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--server", default="127.0.0.1:5555")
    ap.add_argument("--T", type=float, default=120.0)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--k_z", type=float, default=1.0)
    ap.add_argument("--yaw_max", type=float, default=2 * math.pi)
    ap.add_argument("--loom_gain_cam", type=float, default=0.586, help="camera -> planar loom units (test_looming3d.py)")
    ap.add_argument("--base", type=int, default=3, help="looming baseline in ticks")
    ap.add_argument("--settle", type=float, default=1.0, help="hover time before the run (multicopter)")
    ap.add_argument("--stepper", choices=["gzpy", "cli"], default="gzpy")
    ap.add_argument("--depth_is_range", action="store_true", help="depth images hold ray range instead of planar depth")
    ap.add_argument("--wait_timeout", type=float, default=10.0)
    ap.add_argument("--grace", type=float, default=0.3, help="wall seconds a sensor may take after the clock has arrived")
    ap.add_argument("--max_stale", type=int, default=50, help="abort after this many stale ticks in a row")
    a = ap.parse_args()
    wd = Path(a.world_dir)
    meta = json.loads((wd / "forest.json").read_text())
    names = [d["name"] for d in meta["drones"]]
    B = len(names)
    cams = [Cam(c["yaw"], c["hfov"], c["width"], c["height"]) for c in meta["cams"]]
    sides = [c["side"] for c in meta["cams"]]
    est = [LoomEstimator(cams, base=a.base, gain=a.loom_gain_cam, depth_is_range=a.depth_is_range) for _ in names]
    dt, n_phys = meta["ctrl_dt"], int(round(meta["ctrl_dt"] / meta["phys_step"]))
    rclpy.init()
    node = Bridge(meta, names)
    stepper = Stepper(meta["world"], a.stepper)
    srv = Server(a.server)
    info = srv.call({"cmd": "init", "B": B})
    node.get_logger().info(f"server: {info}")

    def publish(fwd, vz_hold, yaw):
        for i, n in enumerate(names):
            m = Twist()
            m.linear.x = float(fwd[i])
            od = node.odom[n]
            z = od.pose.pose.position.z if od is not None else meta["alt"]
            m.linear.z = float(a.k_z * (meta["alt"] - z)) if vz_hold else 0.0
            m.angular.z = float(np.clip(yaw[i], -a.yaw_max, a.yaw_max))
            node.cmd_pub[n].publish(m)

    # settle: enable the velocity controllers and hover
    for _ in range(5):
        for n in names:
            node.en_pub[n].publish(Bool(data=True))
        rclpy.spin_once(node, timeout_sec=0.05)
    t_sim = 0.0
    for _ in range(int(round(a.settle / dt))):
        publish(np.zeros(B), True, np.zeros(B))
        prev = node.stamps(sides)
        stepper.step(n_phys)
        t_sim += dt
        node.wait(t_sim, prev, sides, a.grace, a.wait_timeout)
    silent = [k for k, v in node.stamps(sides).items() if v is None]
    if silent:
        node.get_logger().error(f"no data from {silent[:6]}{' ...' if len(silent) > 6 else ''}: check the world, "
                                f"bridge.yaml and rendering (logs/g4_{a.tag}_gz.log, _bridge.log)")
        srv.call({"cmd": "close"})
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(2)
    n_ticks = int(round(a.T / dt))
    log = {k: [] for k in ("t", "pos", "yaw", "cmd", "spd", "loomL", "loomR", "omega", "sacc", "n_nb")}
    stale, run_stale, aborted, last_t, last_loom = 0, 0, False, [None] * B, [(0.0, 0.0)] * B
    off_r, off_x = meta.get("r_uav", 0.0), meta.get("x_cam", 0.0)      # camera range -> centre distance of a neighbour
    done = np.zeros(B, bool)
    t_wall = time.time()
    for k in range(n_ticks):
        L, Rr, om, he, nd, nbb, pos, yaw = [], [], [], [], [], [], [], []
        for i, n in enumerate(names):
            dep = [img_array(node.depth[n][s]) for s in sides]
            lab = [img_array(node.seg[n][s]) for s in sides] if node.use_seg else None
            ts = stamp(node.depth[n][sides[0]])
            w = node.imu[n].angular_velocity.z
            if last_t[i] is not None and ts <= last_t[i]:        # same frame as last tick: keep the estimate
                l_, r_ = last_loom[i]
            else:
                l_, r_, _ = est[i].update(ts, dep, w, 0.0 if last_t[i] is None else ts - last_t[i])
                last_t[i], last_loom[i] = ts, (l_, r_)
            od = node.odom[n].pose.pose
            psi = yaw_of(od.orientation)
            if node.use_seg:
                d_nb, b_nb = neighbours(cams, lab, dep, drone_label=meta["labels"]["drone"], depth_is_range=a.depth_is_range)
            else:
                oth = [[o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z]
                       for m_, o in node.odom.items() if m_ != n]
                d_nb, b_nb = neighbours_depth(cams, dep, (od.position.x, od.position.y), od.position.z, psi, oth,
                                              x_cam=off_x, r_uav=off_r, depth_is_range=a.depth_is_range)
            # the camera sees the neighbour's surface from a point ahead of the own centre; the rule and the
            # planar simulators use centre distances
            d_nb = d_nb + off_r + off_x * np.cos(np.nan_to_num(b_nb))
            L.append(l_); Rr.append(r_); om.append(w)
            he.append(math.atan2(math.sin(-psi), math.cos(-psi)))       # goal heading 0 (+x)
            nd.append(d_nb.tolist()); nbb.append(b_nb.tolist())
            pos.append([od.position.x, od.position.y, od.position.z]); yaw.append(psi)
        rep = srv.call({"cmd": "step", "loom_L": L, "loom_R": Rr, "omega": om, "nb_d": nd, "nb_b": nbb, "heading_err": he})
        pos = np.array(pos)
        done |= pos[:, 0] >= meta["goal_x"]
        fwd = np.where(done, 0.0, a.speed * np.array(rep["speed"]))
        publish(fwd, True, np.where(done, 0.0, rep["yaw"]))
        for key, v in zip(("t", "pos", "yaw", "cmd", "spd", "loomL", "loomR", "omega", "sacc"),
                          (node.sim_now(), pos, yaw, rep["yaw"], rep["speed"], L, Rr, om, rep["sacc"])):
            log[key].append(v)
        log["n_nb"].append([int(np.isfinite(np.array(x)).sum()) for x in nd])
        if done.all():
            break
        prev = node.stamps(sides)
        stepper.step(n_phys)
        t_sim += dt
        r_wait = node.wait(t_sim, prev, sides, a.grace, a.wait_timeout)
        if r_wait == 0:
            run_stale = 0
        else:
            stale += 1
            run_stale += 1
            if r_wait < 0 or run_stale > a.max_stale:
                node.get_logger().error(f"tick {k}: sensors or clock not updating ({r_wait}); aborting")
                aborted = True
                break
    summary = srv.call({"cmd": "close"})
    out = ROOT / "results" / "t4"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"g4_{a.tag}.npz", **{k: np.array(v, np.float32) for k, v in log.items()})
    (out / f"g4_{a.tag}.json").write_text(json.dumps({"args": vars(a), "world": str(wd), "server_init": info,
                                                     "server_close": summary, "ticks": len(log["t"]), "stale_ticks": stale, "aborted": aborted,
                                                     "all_reached_goal": bool(done.all()), "wall_s": round(time.time() - t_wall, 1)},
                                                    indent=1))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

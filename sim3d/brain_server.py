"""T4 / G3: controller server on the Windows GPU for the Gazebo bridge (sim3d/g_bridge.py in WSL).

Runs the same SwarmController as the planar simulators (tools/exp/swarm_ctrl.py) for B drones. The
bridge sends one JSON line per control tick and gets one back (newline-delimited JSON over TCP, no
pickles; one client per server run):
  -> {"cmd": "init", "B": 5}                                  <- {"ok": true, "kind": ..., "rule": ...}
  -> {"cmd": "step", "loom_L": [B], "loom_R": [B], "omega": [B],
      "nb_d": [[K] x B], "nb_b": [[K] x B], "heading_err": [B]} <- {"yaw": [B], "speed": [B], "sacc": [B]}
  -> {"cmd": "close"}                                         <- {"ok": true, "saccades_per_drone": [B], ...}
Heading hold (traversal task): outside saccades, yaw += k_h * heading_err (compass; same for every
controller, 0 disables it). Writes results/t4/server_<tag>.json at close.
Formation keeping (--hold_slots, tools/exp/formation.py): followers keep station on the drone ahead of them
in the arrow, from the neighbours the bridge reports and the compass; it adds a heading offset to the heading
hold and scales the speed. It acts the same way for every controller; saccades still override it.
Fly rule scale: pass --bl_m = 4 x r_uav of the airframe (0.4 for the 0.1 m kinematic body, 1.0 for the
0.25 m multicopter), so the flies' 0.5 BL exclusion core sits on the drones' contact distance (2 r_uav).

Default bind 127.0.0.1 (works from WSL2 with networkingMode=mirrored). With WSL2 NAT networking use
--host 0.0.0.0 (Windows will ask whether python may accept connections).

  envs/core/Scripts/python.exe sim3d/brain_server.py --kind brain_sacc --tag forest_s0_brain
"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "exp"))
import stageA_avoid as SA  # noqa: E402
from formation import FormationHold  # noqa: E402
from swarm_ctrl import KINDS, SwarmController, rule_params  # noqa: E402


def arr(x, B):
    a = np.asarray(x, float)
    return a if a.shape[0] == B else np.resize(a, B)


def serve(a):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((a.host, a.port))
    srv.listen(1)
    print(f"listening on {a.host}:{a.port} ({a.kind})", flush=True)
    conn, addr = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    print("client", addr, flush=True)
    f = conn.makefile("rwb")
    C, B, R, H, ticks, t0 = None, 0, None, None, 0, time.time()
    yaw_log = []
    try:
        for line in f:
            msg = json.loads(line)
            if msg["cmd"] == "init":
                B = int(msg["B"])
                if a.kind.endswith("_rule"):
                    R = rule_params(a.rule, a.bl_m, a.v_fly, a.speed, r3=a.r3)
                yoke = None
                if a.kind == "yoked":
                    src = np.load(a.yoke_from)["cmd"]                 # (T, B) commands of an earlier run
                    yoke = np.roll(src, -1, axis=1)
                C = SwarmController(a.kind, B, reflex_thr=a.reflex_thr, r_sep=a.r_sep, rule=R,
                                    rand_rate=a.rand_rate, seed=a.seed, yoke=yoke)
                if a.hold_slots:
                    slots = [int(x) for x in a.hold_slots.split(",")]
                    if len(slots) != B:
                        raise ValueError(f"--hold_slots has {len(slots)} entries for {B} drones")
                    H = FormationHold(slots, a.hold_spacing)
                rep = {"ok": True, "kind": a.kind, "rule": R, "loom_gain": SA.LOOM_GAIN, "side_gain": SA.SIDE_GAIN,
                       "formation_hold": None if H is None else {"slots": slots, "spacing": a.hold_spacing}}
            elif msg["cmd"] == "step":
                nb_d = np.asarray(msg.get("nb_d", [[]] * B), float).reshape(B, -1)
                nb_b = np.asarray(msg.get("nb_b", [[]] * B), float).reshape(B, -1)
                s = {"loom_L": arr(msg["loom_L"], B), "loom_R": arr(msg["loom_R"], B), "omega": arr(msg["omega"], B),
                     "nb_d": nb_d, "nb_b": nb_b}
                cmd, spd = C.step(s)
                active = C.active.copy()                # the mask used for this tick's command (also for yoked)
                err = arr(msg.get("heading_err", np.zeros(B)), B)
                spd = np.ones(B) if spd is None else np.asarray(spd, float)
                if H is not None:
                    f_spd, f_off = H.step(nb_d, nb_b, err)
                    err = err + f_off                       # heading target of the slot
                    spd = spd * f_spd
                if a.heading_hold > 0:
                    cmd = np.where(active, cmd, np.clip(cmd + a.heading_hold * err, -SA.YAW_CONT, SA.YAW_CONT))
                yaw_log.append(np.asarray(cmd, float))
                ticks += 1
                rep = {"yaw": np.round(cmd, 5).tolist(), "speed": np.round(spd, 4).tolist(), "sacc": active.astype(int).tolist()}
            elif msg["cmd"] == "close":
                d = np.array(C.dirs).reshape(-1, 2)
                T = ticks * SA.DT
                rep = {"ok": True, "ticks": ticks, "sim_s": round(T, 3), "wall_s": round(time.time() - t0, 1),
                       "saccades_per_drone": C.sac.count.tolist(),
                       "saccades_per_s": round(float(C.sac.count.mean() / max(T, 1e-9)), 3),
                       "left_fraction": round(float((d[:, 1] > 0).mean()), 3) if len(d) else None,
                       "formation_hold": None if H is None else H.summary(ticks)}
                out = ROOT / "results" / "t4"
                out.mkdir(parents=True, exist_ok=True)
                (out / f"server_{a.tag}.json").write_text(json.dumps({"args": vars(a), **rep, "rule": R}, indent=1))
                np.savez_compressed(out / f"server_{a.tag}_cmd.npz", cmd=np.array(yaw_log, np.float32))
                f.write((json.dumps(rep) + "\n").encode()); f.flush()
                break
            else:
                rep = {"error": f"unknown cmd {msg['cmd']}"}
            f.write((json.dumps(rep) + "\n").encode())
            f.flush()
    finally:
        if C is not None:
            C.close()
        f.close(); conn.close(); srv.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--kind", choices=KINDS, default="brain_sacc")
    ap.add_argument("--loom_gain", type=float, default=1.0)
    ap.add_argument("--side_gain", default="0.7925,1")
    ap.add_argument("--reflex_thr", type=float, default=0.3)
    ap.add_argument("--r_sep", type=float, default=0.3)
    ap.add_argument("--rule", default="auto")
    ap.add_argument("--r3", action="store_true")
    ap.add_argument("--bl_m", type=float, default=0.4)
    ap.add_argument("--v_fly", type=float, default=3.91)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--rand_rate", type=float, default=1.0)
    ap.add_argument("--heading_hold", type=float, default=1.0, help="yaw gain on the compass heading error (0 = off)")
    ap.add_argument("--hold_slots", default="", help="formation keeping: slot side per drone, 0 leader, 1 left, -1 right")
    ap.add_argument("--hold_spacing", type=float, default=1.5)
    ap.add_argument("--yoke_from", default="", help="server_<tag>_cmd.npz of an earlier run (kind yoked)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="test")
    a = ap.parse_args()
    SA.LOOM_GAIN = a.loom_gain
    SA.SIDE_GAIN["L"], SA.SIDE_GAIN["R"] = (float(v) for v in a.side_gain.split(","))
    serve(a)


if __name__ == "__main__":
    main()

"""Check brain_server.py: the TCP protocol returns the same commands as calling SwarmController directly.

A planar forest run (1 world x 5 drones, 300 ticks) with the direct controller records every sensor dict
and command; the same sensor dicts are then replayed through a server subprocess (heading hold off) and
the returned commands compared. Default kind reflex_rule (CPU, deterministic); --kind brain_sacc also
works when the GPU is free (the spiking model is stochastic, so only the protocol is checked then).

  envs/core/Scripts/python.exe sim3d/test_server.py [--kind reflex_rule]
"""
import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "exp"))
import stageA_avoid as SA  # noqa: E402
from sim2d.forest import ForestSwarm  # noqa: E402
from swarm_ctrl import SwarmController, rule_params  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="reflex_rule")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument("--ticks", type=int, default=300)
    a = ap.parse_args()
    SA.SIDE_GAIN["L"], SA.SIDE_GAIN["R"] = 0.7925, 1.0
    R = rule_params("auto") if a.kind.endswith("_rule") else None
    env = ForestSwarm(1, 5, seed=3)
    C = SwarmController(a.kind, 5, rule=R, seed=0)
    S, Y = [], []
    for _ in range(a.ticks):
        s = env.sense()
        cmd, spd = C.step(s)
        S.append(s); Y.append(cmd)
        env.step(cmd, SA.DT, spd)
    C.close()
    srv = subprocess.Popen([sys.executable, str(ROOT / "sim3d" / "brain_server.py"), "--kind", a.kind, "--port", str(a.port),
                            "--heading_hold", "0", "--tag", "selftest"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    sock = None
    for _ in range(100):
        if srv.poll() is not None:                        # the server died (for example: port in use)
            raise SystemExit("server exited before accepting a connection:\n" + srv.stdout.read().decode(errors="replace")[-2000:])
        try:
            sock = socket.create_connection(("127.0.0.1", a.port), timeout=1)
            break
        except OSError:
            time.sleep(0.2)
    if sock is None:
        srv.kill()
        raise SystemExit("server did not start listening")
    f = sock.makefile("rwb")

    def call(m):
        f.write((json.dumps(m) + "\n").encode()); f.flush()
        return json.loads(f.readline())
    print(call({"cmd": "init", "B": 5}))
    err, t0 = [], time.time()
    for s, y in zip(S, Y):
        rep = call({"cmd": "step", "loom_L": s["loom_L"].tolist(), "loom_R": s["loom_R"].tolist(), "omega": s["omega"].tolist(),
                    "nb_d": s["nb_d"].tolist(), "nb_b": s["nb_b"].tolist()})
        err.append(np.abs(np.array(rep["yaw"]) - y).max())
    dt = (time.time() - t0) / len(S)
    print(call({"cmd": "close"}))
    srv.wait(timeout=60)
    res = {"kind": a.kind, "ticks": len(S), "max_abs_yaw_diff": float(np.max(err)), "ms_per_tick_roundtrip": round(dt * 1000, 2)}
    print(json.dumps(res))
    for p in (ROOT / "results" / "t4").glob("server_selftest*"):
        p.unlink()


if __name__ == "__main__":
    main()

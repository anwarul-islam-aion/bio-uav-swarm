"""T4 / G4 run matrix, started on Windows: for every forest and controller, start the controller server
(core env, GPU for the brain kinds), run the Gazebo side in WSL (sim3d/run_g4.sh) and wait. Then score
everything with analyze_g4.py.

Main matrix on the kinematic body, 3 forests x
{straight, reflex, brain_sacc, brain_rule}, 5 drones; secondary on the X3-like multicopter (forest 0;
straight, reflex, brain_sacc), whose yaw torque limits a saccade to about 11 deg (docs/GAZEBO_SETUP.md).
A 1-drone check first (--drones 1). Worlds are generated if missing (sim3d/worlds/forest_s<seed>[_n<drones>]).

  envs/core/Scripts/python.exe sim3d/g4_matrix.py --seeds 0,1,2 --kinds straight,reflex,brain_sacc,brain_rule
  envs/core/Scripts/python.exe sim3d/g4_matrix.py --seeds 0 --kinds reflex --drones 1 --T 30      (first check)
Options: --wsl_server_host (address of Windows as seen from WSL; "auto": 127.0.0.1 with mirrored networking,
else the WSL default gateway, with the server bound to 0.0.0.0), --dynamics multicopter|kinematic,
--neighbours depth|seg (worlds written with another setting are regenerated), --dry_run (print the commands only).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / "envs" / "core" / "Scripts" / "python.exe")


def wsl_path(p: Path) -> str:
    s = str(p.resolve())
    return "/mnt/" + s[0].lower() + s[2:].replace("\\", "/")


def wsl_host():
    """(address of Windows from WSL, server bind address)."""
    cfg = Path.home() / ".wslconfig"
    if cfg.exists() and "networkingmode=mirrored" in cfg.read_text(errors="ignore").replace(" ", "").lower():
        return "127.0.0.1", "127.0.0.1"
    r = subprocess.run(["wsl.exe", "-e", "ip", "route"], capture_output=True, text=True, timeout=60)
    for line in r.stdout.splitlines():
        if line.startswith("default"):
            return line.split()[2], "0.0.0.0"
    raise SystemExit("could not find the Windows address from WSL (ip route); pass --wsl_server_host")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--kinds", default="straight,reflex,brain_sacc,brain_rule")
    ap.add_argument("--drones", type=int, default=5)
    ap.add_argument("--dynamics", default="kinematic", choices=["multicopter", "kinematic"])
    ap.add_argument("--summary", default="", help="analyze_g4 output name (default g4_summary_<dynamics>.json)")
    ap.add_argument("--T", type=float, default=120.0)
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--wsl_server_host", default="auto")
    ap.add_argument("--server_bind", default="", help="default: 127.0.0.1 with mirrored networking, else 0.0.0.0")
    ap.add_argument("--neighbours", default="depth", choices=["depth", "seg"])
    ap.add_argument("--formation", default="arrow", choices=["arrow", "line"], help="start layout (gen_world.py)")
    ap.add_argument("--no_hold", action="store_true", help="arrow start without formation keeping in flight")
    ap.add_argument("--loom_gain", type=float, default=1.0, help="brain write-in gain g; tags get _lg<g> when not 1")
    ap.add_argument("--density", type=float, default=0.15, help="trees per m^2; worlds get _d<density> when not 0.15")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.wsl_server_host == "auto":
        a.wsl_server_host, bind = wsl_host()
        a.server_bind = a.server_bind or bind
    a.server_bind = a.server_bind or "127.0.0.1"
    print(f"server {a.server_bind}:{a.port}, reached from WSL at {a.wsl_server_host}", flush=True)
    tags = []
    for seed in (int(s) for s in a.seeds.split(",")):
        wname = f"forest_s{seed}" + ("" if a.drones == 5 else f"_n{a.drones}") + ("" if a.dynamics == "multicopter" else "_kin")
        wname += "" if a.density == 0.15 else f"_d{a.density:g}"
        wd = ROOT / "sim3d" / "worlds" / wname
        fj = wd / "forest.json"
        old = json.loads(fj.read_text()) if fj.exists() else {}
        if (not (wd / "world.sdf").exists() or old.get("neighbours", "seg") != a.neighbours
                or (a.drones > 1 and old.get("formation", "line") != a.formation)):
            subprocess.run([PY, "-I", str(ROOT / "sim3d" / "gen_world.py"), "--seed", str(seed), "--drones", str(a.drones),
                            "--dynamics", a.dynamics, "--neighbours", a.neighbours, "--formation", a.formation,
                            "--density", str(a.density), "--out", str(wd)], check=True)
        meta = json.loads((wd / "forest.json").read_text())
        bl_m = meta.get("bl_m", 4 * meta["r_uav"])              # fly rule scale: 0.5 BL = contact distance 2 r_uav
        for kind in a.kinds.split(","):
            tag = f"{wname}_{kind}" + ("" if a.loom_gain == 1.0 else f"_lg{a.loom_gain:g}")
            srv_cmd = [PY, str(ROOT / "sim3d" / "brain_server.py"), "--kind", kind, "--port", str(a.port),
                       "--host", a.server_bind, "--tag", tag, "--seed", str(seed), "--bl_m", str(bl_m),
                       "--loom_gain", str(a.loom_gain)]
            if meta.get("formation") == "arrow" and len(meta["drones"]) > 1 and not a.no_hold:
                slots = [0] + [int(np.sign(d["y"])) for d in meta["drones"][1:]]
                srv_cmd += ["--hold_slots", ",".join(map(str, slots)), "--hold_spacing", str(meta["spacing"])]
            wsl_cmd = ["wsl.exe", "-e", "bash", "-lc",
                       f"cd '{wsl_path(ROOT)}' && bash sim3d/run_g4.sh 'sim3d/worlds/{wname}' '{tag}' "
                       f"--server {a.wsl_server_host}:{a.port} --T {a.T}"]
            print(" ".join(srv_cmd)); print(" ".join(wsl_cmd), flush=True)
            if a.dry_run:
                continue
            srv = subprocess.Popen(srv_cmd)
            time.sleep(60 if kind.startswith("brain") else 5)          # the brain loads the connectome first
            t0 = time.time()
            rc = subprocess.run(wsl_cmd).returncode
            try:
                srv.wait(timeout=120)
            except subprocess.TimeoutExpired:
                srv.kill()
            print(f"{tag}: exit {rc}, {time.time() - t0:.0f} s", flush=True)
            if rc == 0:
                tags.append(tag)
    if tags and not a.dry_run:
        subprocess.run([PY, "-I", str(ROOT / "sim3d" / "analyze_g4.py"), "--tags", ",".join(tags),
                        "--out", a.summary or f"g4_summary_{a.dynamics}.json"])


if __name__ == "__main__":
    sys.exit(main())

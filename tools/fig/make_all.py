"""Rebuild every summary and plot from whatever results exist (CPU only, a few minutes).

Order: the summaries (t1_summary.py, t3_summary.py, analyze_g4.py, each only if its inputs exist), then
every plot. A figure that fails is reported and the rest still run.

  envs/core/Scripts/python.exe -I tools/fig/make_all.py [--no_summaries]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
FIGS = ["single_uav", "circuit", "robustness", "fly_groups", "swarm"]


def run(script, *args):
    r = subprocess.run([PY, "-I", str(script), *args], capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
    print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {script.name}: {tail[0][:160]}", flush=True)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_summaries", action="store_true")
    a = ap.parse_args()
    fails = 0
    if not a.no_summaries:
        sa = ROOT / "results" / "stageA"
        for s in range(3):                                   # saccade direction at onset (single_uav panel d), once per finished seed
            tag = f"t1_cal_s{s}"
            ctrls = [c for c in ("brain_sacc", "yoked_brain_sacc", "rand_sacc", "reflex", "brain_sacc_mirror")
                     if (sa / f"cmds_{tag}_{c}.npz").exists()]
            f_rep = sa / f"replay_{tag}.json"
            old = json.loads(f_rep.read_text()) if f_rep.exists() else {}
            stale = any(c not in old or "away_per_agent" not in old[c] for c in ctrls)      # new controller or old format
            if len(ctrls) >= 4 and stale:
                fails += not run(ROOT / "tools" / "exp" / "stageA_replay.py", "--tag", tag, "--seed", str(s), "--ctrls", ",".join(ctrls))
        if list(sa.glob("avoid_t1_cal_s*.json")):
            fails += not run(ROOT / "tools" / "exp" / "t1_summary.py")
        if list((ROOT / "results" / "t3").glob("forest_w*_s*.json")):
            fails += not run(ROOT / "tools" / "exp" / "t3_summary.py")
        runs = [p.stem[3:] for p in (ROOT / "results" / "t4").glob("g4_*.json") if not p.stem.startswith("g4_summary")]
        five = [t for t in runs if not t.split("_")[2].startswith("n")          # forest_s<k>_n<d>_...: 1-drone checks
                and not t.endswith(("_nohold", "_holdtrial"))]                   # formation trial runs (2026-11-20)
        for name, tags in (("kinematic", [t for t in five if "_kin_" in t]), ("multicopter", [t for t in five if "_kin_" not in t])):
            if tags:                                  # 5-drone runs only; one summary per airframe
                fails += not run(ROOT / "sim3d" / "analyze_g4.py", "--tags", ",".join(sorted(tags)), "--out", f"g4_summary_{name}.json")
    for f in FIGS:
        fails += not run(ROOT / "tools" / "fig" / f"{f}.py")
    print(f"{fails} failed; outputs in results/plots/")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

"""Stage A2: shared-space swarm. Can the connectome loom pathway keep agents apart from each other?

Design:
  W worlds x A agents (default 4 x 8 = 32 brains in one GPU batch), each world an 8 x 8 m torus, no posts.
  Agents see each other as moving obstacles (visual radius = body radius 0.1 m; true closing speed),
  same kinematics, gusts and write-in / read-out as stage A (tools/exp/stageA_avoid.py).
  Controllers: straight, reflex (threshold 0.3 rad/s, the efficient point of the stage A frontier),
  brain_sacc (write-in gain 1), yoked_brain_sacc (agent b replays agent b+1's commands; no coupling to
  its own view), rand_sacc (Poisson saccades at the brain's rate, random direction).
  Primary metric: agent-agent contacts (centre distance < 0.2 m) per 100 m. Secondary: agents without
  contact, saccades/s, median nearest-neighbour distance, time fraction with NN < 0.5 m, polarisation
  (|mean heading vector| per world). Paired per agent (same start poses and gust seeds), bootstrap over
  agents and over worlds.
Writes results/stageA2/swarm_<tag>.json.

  envs/core/Scripts/python.exe tools/exp/stageA2_swarm.py --worlds 4 --agents 8 --T 30
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stageA_avoid as SA  # noqa: E402
from sim2d.swarm import SwarmField  # noqa: E402

DT = SA.DT
CMDS = {}


def run(ctrl, a):
    env = SwarmField(a.worlds, a.agents, arena=a.arena, n_posts=a.posts, dist_sd=a.gust, yaw_max=2 * np.pi, seed=a.seed)
    B = env.B
    sac = SA.Saccader(B)
    brain = SA.Brain(B, full=False, seed=a.seed, null_seed=1 if ctrl.endswith("_null") else None) \
        if ctrl.startswith("brain") else None
    n_ticks = int(round(a.T / DT))
    if ctrl.startswith("yoked_"):
        yoke = np.roll(CMDS[ctrl[len("yoked_"):]], -1, axis=1)
    rng = np.random.default_rng(a.seed + 99)
    rate = CMDS.get("_brain_sacc_rate", 1.0)
    cmd_log = np.zeros((n_ticks, B), np.float32)
    nn, pol, near, absw = [], [], [], []
    t0 = time.time()
    for k in range(n_ticks):
        s = env.sense()
        nn.append(s["nn_dist"]); near.append(s["nn_dist"] < 0.5); absw.append(np.abs(s["omega"]))
        h = np.stack([np.cos(env.psi), np.sin(env.psi)], -1).reshape(env.W, env.A, 2)
        pol.append(np.linalg.norm(h.mean(1), axis=-1))
        if ctrl.startswith("yoked_"):
            env.step(yoke[k], DT); cmd_log[k] = yoke[k]
            continue
        if ctrl == "straight":
            trig, cont = np.zeros(B, int), np.zeros(B)
        elif ctrl == "reflex":
            dl = s["loom_L"] - s["loom_R"]
            big = np.maximum(s["loom_L"], s["loom_R"]) > a.reflex_thr
            trig = np.where(big & (dl > 0), -1, np.where(big & (dl < 0), 1, 0))
            cont = np.clip(-dl * 1.0, -SA.YAW_CONT, SA.YAW_CONT)
        elif ctrl == "rand_sacc":
            lam = rate / max(1 - rate * (SA.SAC_T + SA.SAC_REFR), 0.05)
            fire = rng.random(B) < lam * DT
            trig = np.where(fire, rng.choice([-1, 1], B), 0)
            cont = np.zeros(B)
        else:
            trig, cont = brain.tick(s)
        active, yaw_s = sac.update(trig)
        cmd = np.where(active, yaw_s, cont)
        cmd_log[k] = cmd
        env.step(cmd, DT)
    wall = time.time() - t0
    CMDS[ctrl] = cmd_log
    if ctrl == "brain_sacc":
        CMDS["_brain_sacc_rate"] = float(sac.count.mean() / a.T)
    out = ROOT / "results" / "stageA2"
    np.savez_compressed(out / f"cmds_{a.tag}_{ctrl}.npz", cmd=cmd_log, agent_hits=env.agent_hits)
    nn = np.array(nn)
    return {"controller": ctrl, "worlds": a.worlds, "agents_per_world": a.agents, "arena_m": a.arena, "posts": a.posts,
            "T_s": a.T, "gust_sd": a.gust, "loom_gain": SA.LOOM_GAIN, "reflex_thr": a.reflex_thr,
            "agent_hits_per_agent": env.agent_hits.tolist(), "post_hits_total": int(env.post_hits.sum()),
            "contacts_per_100m": round(float(env.agent_hits.sum() / env.path.sum() * 100), 2),
            "agents_without_contact": int((env.agent_hits == 0).sum()),
            "saccades_per_s": round(float(sac.count.mean() / a.T), 3),
            "median_nn_m": round(float(np.median(nn)), 3),
            "frac_time_nn_below_0.5m": round(float(np.mean(near)), 4),
            "polarisation_mean": round(float(np.mean(pol)), 3),
            "mean_abs_yaw_rate": round(float(np.mean(absw)), 3),
            "wall_s": round(wall, 1), "realtime_factor": round(a.T / wall, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--arena", type=float, default=8.0)
    ap.add_argument("--posts", type=int, default=0)
    ap.add_argument("--T", type=float, default=30.0)
    ap.add_argument("--gust", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reflex_thr", type=float, default=0.3)
    ap.add_argument("--loom_gain", type=float, default=1.0)
    ap.add_argument("--ctrls", default="straight,reflex,brain_sacc,yoked_brain_sacc,rand_sacc")
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    SA.LOOM_GAIN = a.loom_gain
    out = ROOT / "results" / "stageA2"
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for c in a.ctrls.split(","):
        r = run(c, a)
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "agent_hits_per_agent"}), flush=True)
        (out / f"swarm_{a.tag}.json").write_text(json.dumps(res, indent=1))
    by = {r["controller"]: np.array(r["agent_hits_per_agent"]) for r in res}
    rng = np.random.default_rng(0)
    comp = {}
    for x, y in [("brain_sacc", "yoked_brain_sacc"), ("brain_sacc", "rand_sacc"), ("brain_sacc", "straight"),
                 ("reflex", "straight"), ("brain_sacc", "reflex")]:
        if x not in by or y not in by:
            continue
        diff = by[x] - by[y]
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
        dw = diff.reshape(a.worlds, a.agents).sum(1)
        comp[f"{x}_minus_{y}"] = {"mean_diff_contacts_per_agent": round(float(diff.mean()), 3),
                                  "ci95_agents": [round(float(np.quantile(boot, .025)), 3), round(float(np.quantile(boot, .975)), 3)],
                                  "per_world_diff": dw.tolist(),
                                  "agents_better": int((diff < 0).sum()), "agents_worse": int((diff > 0).sum())}
    if comp:
        print(json.dumps({"paired": comp}), flush=True)
        (out / f"swarm_{a.tag}_paired.json").write_text(json.dumps(comp, indent=1))


if __name__ == "__main__":
    main()

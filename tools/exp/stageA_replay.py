"""Replay saved stage-A yaw commands through the same post field and read what each agent saw
at every saccade onset (mechanism check for docs/ARCHITECTURE.md).

The environment is deterministic given the commands (same field seed, same gust/respawn RNG
sequence), so the replay must reproduce the stored collision counts; that is checked first.
Saccade onset = the commanded yaw rate jumps to +-2 pi rad/s. Reported per controller:
  away_fraction       saccades turning away from the side with more expansion (loom_L vs loom_R)
  loom_at_onset       max(loom_L, loom_R) at onset vs at all ticks (rad/s)
  clearance_at_onset  distance to the nearest post surface at onset vs at all ticks (m)
  ttc_at_onset        clearance / closing speed of the nearest approaching post (s)

  envs/core/Scripts/python.exe -I tools/exp/stageA_replay.py --tag v2 --ctrls brain_sacc,yoked_brain_sacc,rand_sacc
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from sim2d import PostField  # noqa: E402

DT, SAC = 0.009, 2 * np.pi


def replay(cmd, a):
    env = PostField(cmd.shape[1], n_posts=a.posts, dist_sd=a.gust, yaw_max=2 * np.pi, seed=a.seed)
    rec = {k: [] for k in ("loom_L", "loom_R", "clear", "ttc")}
    for k in range(cmd.shape[0]):
        s = env.sense()
        rel = env._rel(env.pos, env.posts)
        d = np.linalg.norm(rel, axis=-1)
        head = np.stack([np.cos(env.psi), np.sin(env.psi)], -1)
        closing = np.einsum("bnk,bk->bn", rel, env.v * head) / np.maximum(d, 1e-6)
        surf = d - env.r_post - env.r_uav
        ttc = np.where(closing > 0, surf / np.maximum(closing, 1e-6), np.inf).min(1)
        rec["loom_L"].append(s["loom_L"]); rec["loom_R"].append(s["loom_R"])
        rec["clear"].append(s["min_dist"]); rec["ttc"].append(ttc)
        env.step(cmd[k], DT)
    return env.collisions, {k: np.array(v) for k, v in rec.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--ctrls", default="brain_sacc,yoked_brain_sacc,rand_sacc")
    ap.add_argument("--posts", type=int, default=100)
    ap.add_argument("--gust", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = {}
    for c in a.ctrls.split(","):
        z = np.load(ROOT / "results" / "stageA" / f"cmds_{a.tag}_{c}.npz", allow_pickle=False)
        cmd, stored = z["cmd"].astype(np.float64), z["collisions"]
        coll, r = replay(cmd, a)
        sac = np.isclose(np.abs(cmd), SAC)
        onset = sac & ~np.vstack([np.zeros((1, cmd.shape[1]), bool), sac[:-1]])
        t, b = np.nonzero(onset)
        dl = r["loom_L"][t, b] - r["loom_R"][t, b]
        turn_left = cmd[t, b] > 0
        has_side = np.abs(dl) > 1e-6
        away = np.where(dl > 0, ~turn_left, turn_left)
        lmax = np.maximum(r["loom_L"], r["loom_R"])
        out[c] = {"replay_matches_stored_collisions": bool(np.array_equal(coll, stored)),
                  "saccades": int(len(t)),
                  "saccades_with_loom_asymmetry": int(has_side.sum()),
                  "away_fraction": round(float(away[has_side].mean()), 3) if has_side.any() else None,
                  "loom_at_onset_median": round(float(np.median(lmax[t, b])), 3),
                  "loom_all_ticks_median": round(float(np.median(lmax)), 3),
                  "clearance_at_onset_median_m": round(float(np.median(r["clear"][t, b])), 3),
                  "clearance_all_ticks_median_m": round(float(np.median(r["clear"])), 3),
                  "ttc_at_onset_median_s": round(float(np.median(r["ttc"][t, b])), 2),
                  "ttc_all_ticks_median_s": round(float(np.median(r["ttc"][np.isfinite(r["ttc"])])), 2)}
        # per agent, for intervals over agents (saccades of one agent are not independent)
        B = cmd.shape[1]
        out[c]["saccades_with_side_per_agent"] = np.bincount(b[has_side], minlength=B).tolist()
        out[c]["away_per_agent"] = np.bincount(b[has_side], weights=away[has_side].astype(float), minlength=B).astype(int).tolist()
        print(json.dumps({c: out[c]}), flush=True)
    (ROOT / "results" / "stageA" / f"replay_{a.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""T4 / G4: score Gazebo runs from the logged odometry (results/t4/g4_<tag>.npz + .json) and the world's
ground truth (forest.json). Per drone: tree contacts (entries into centre distance < r_tree + r_uav,
horizontal), drone contacts (entries into < 2 r_uav), goal reached (x >= goal_x), time to goal, path
length, minimum tree clearance, saccades per second. Per run and per controller: pooled numbers; brain vs
other controllers paired per drone on the same forest (bootstrap over drones).
Writes results/t4/g4_summary.json and prints a Markdown table.

  envs/core/Scripts/python.exe -I sim3d/analyze_g4.py [--tags forest_s0_brain_sacc,...]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "t4"


def formation_error(pos, world):
    """Arrow formation (gen_world.py --formation arrow): per follower, the distance (m) between its position
    relative to its anchor (the drone one row ahead, one step towards the centre) and the slot offset
    (-spacing, +-spacing), in the goal frame, per tick. None for other layouts."""
    if world.get("formation") != "arrow" or len(world["drones"]) < 2:
        return None
    sp = world["spacing"]
    start = np.array([[d["x"], d["y"]] for d in world["drones"]])
    errs = {}
    for i in range(1, len(start)):
        want_anchor = start[i] + [sp, -np.sign(start[i, 1]) * sp]
        a = int(np.argmin(np.hypot(*(start - want_anchor).T)))
        rel = pos[:, i] - pos[:, a]
        errs[i] = np.hypot(rel[:, 0] - (start[i, 0] - start[a, 0]), rel[:, 1] - (start[i, 1] - start[a, 1]))
    return errs


def entries(mask):
    """mask (T, B) -> number of False->True transitions per drone (a contact that lasts counts once)."""
    m = np.asarray(mask, bool)
    return (m[0].astype(int) + (m[1:] & ~m[:-1]).sum(0))


def score(tag):
    log = np.load(RES / f"g4_{tag}.npz")
    meta_run = json.loads((RES / f"g4_{tag}.json").read_text())
    wd = Path(meta_run["world"])
    wd = wd if wd.is_absolute() else ROOT / wd
    world = json.loads((wd / "forest.json").read_text())
    pos = log["pos"][..., :2]                                     # (T, B, 2)
    T, B, _ = pos.shape
    trees = np.array(world["trees"]) if world["trees"] else np.zeros((0, 3))
    r_uav = world["r_uav"]
    dt = world["ctrl_dt"]
    if len(trees):
        d_tree = np.linalg.norm(pos[:, :, None, :] - trees[None, None, :, :2], axis=-1) - trees[None, None, :, 2]   # surface dist
        tree_in = (d_tree < r_uav).any(2)
        clear = d_tree.min(2) - r_uav
    else:
        tree_in, clear = np.zeros((T, B), bool), np.full((T, B), np.inf)
    dd = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1)
    dd[:, np.arange(B), np.arange(B)] = np.inf
    drone_in = (dd < 2 * r_uav).any(2)
    reached = pos[:, :, 0] >= world["goal_x"]
    t_goal = np.where(reached.any(0), reached.argmax(0) * dt, np.nan)
    step = np.linalg.norm(np.diff(pos, axis=0), axis=-1)
    path = step.sum(0)
    sacc = log["sacc"].astype(bool)
    n_sacc = entries(sacc)
    per_drone = {"tree_contacts": entries(tree_in).tolist(), "drone_contacts": entries(drone_in).tolist(),
                 "reached_goal": reached.any(0).tolist(), "time_to_goal_s": np.round(t_goal, 2).tolist(),
                 "path_m": np.round(path, 2).tolist(), "min_tree_clearance_m": np.round(clear.min(0), 3).tolist(),
                 "saccades": n_sacc.tolist()}
    fe = formation_error(pos, world)
    if fe is not None:
        per_drone["formation_error_median_m"] = [None] + [round(float(np.median(fe[i])), 3) for i in sorted(fe)]
        per_drone["formation_error_p90_m"] = [None] + [round(float(np.quantile(fe[i], 0.9)), 3) for i in sorted(fe)]
    kind = meta_run["server_init"].get("kind", "?")
    lg = meta_run["server_init"].get("loom_gain", 1.0)
    if lg is not None and abs(float(lg) - 1.0) > 1e-9:
        kind = f"{kind}_lg{float(lg):g}"          # low write-in gain is its own controller (not paired with brain_sacc)
    return {"tag": tag, "kind": kind, "world": str(wd.name), "drones": B, "ticks": int(T), "sim_s": round(T * dt, 2),
            "stale_ticks": meta_run.get("stale_ticks"), "per_drone": per_drone,
            "tree_contacts_per_100m": round(float(np.sum(per_drone["tree_contacts"]) / max(path.sum(), 1e-9) * 100), 2),
            "drone_contacts_per_100m": round(float(np.sum(per_drone["drone_contacts"]) / max(path.sum(), 1e-9) * 100), 2),
            "drones_clean_and_through": int(sum((t + d) == 0 and r for t, d, r in zip(per_drone["tree_contacts"],
                                                                                        per_drone["drone_contacts"],
                                                                                        per_drone["reached_goal"]))),
            "saccades_per_s": round(float(n_sacc.mean() / max(T * dt, 1e-9)), 3),
            "formation_error_median_m": None if fe is None else round(float(np.median(np.concatenate(list(fe.values())))), 3),
            "formation_hold": meta_run["server_init"].get("formation_hold") is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="", help="comma list; default all g4_*.json in results/t4")
    ap.add_argument("--out", default="g4_summary.json", help="file name in results/t4 (one per airframe: the paired "
                    "differences pool every world given)")
    a = ap.parse_args()
    tags = a.tags.split(",") if a.tags else sorted(p.stem[3:] for p in RES.glob("g4_*.json") if not p.stem.startswith("g4_summary"))
    runs = [score(t) for t in tags]
    rng = np.random.default_rng(0)
    paired = {}
    by = {}
    for r in runs:
        by.setdefault(r["world"], {})[r["kind"]] = r
    for kind in sorted({r["kind"] for r in runs} - {"brain_sacc"}):
        diffs = []
        for w, d in by.items():
            if "brain_sacc" in d and kind in d:
                x, y = d["brain_sacc"]["per_drone"], d[kind]["per_drone"]
                diffs += list(np.add(x["tree_contacts"], x["drone_contacts"]) - np.add(y["tree_contacts"], y["drone_contacts"]))
        if diffs:
            diffs = np.array(diffs, float)
            bs = [diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(5000)]
            paired[f"brain_sacc_minus_{kind}"] = {"mean_contacts_per_drone": round(float(diffs.mean()), 3),
                                                  "ci95": [round(float(np.quantile(bs, .025)), 3), round(float(np.quantile(bs, .975)), 3)],
                                                  "n_drones": int(len(diffs))}
    print("| Run | Controller | Tree / 100 m | Drone / 100 m | Clean and through | Saccades / s | Stale ticks |")
    print("|---|---|---|---|---|---|---|")
    for r in runs:
        print(f"| {r['tag']} | {r['kind']} | {r['tree_contacts_per_100m']} | {r['drone_contacts_per_100m']} | "
              f"{r['drones_clean_and_through']}/{r['drones']} | {r['saccades_per_s']} | {r['stale_ticks']} |")
    for k, v in paired.items():
        print(f"- {k}: {v}")
    (RES / a.out).write_text(json.dumps({"runs": runs, "paired": paired}, indent=1))


if __name__ == "__main__":
    main()

"""Summarise T3 (docs/ARCHITECTURE.md): pool seeds per condition (W1 main, W2 stress), contacts per
controller, paired tests over worlds, and spacing loss vs the fly control group with a bootstrap over
worlds. Reads results/t3/forest_<cond>_s<seed>.json, writes results/t3/t3_summary.json and prints
Markdown tables.

  envs/core/Scripts/python.exe tools/exp/t3_summary.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3_forest import boot, loss_from_counts, spacing_loss_boot  # noqa: E402

RES = ROOT / "results" / "t3"
PAIRS = [("brain_sacc", "yoked_brain_sacc"), ("brain_sacc", "rand_sacc"), ("brain_sacc", "brain_sacc_null"),
         ("brain_sacc", "straight"), ("brain_sacc", "brain_sacc_mirror"), ("brain_sacc", "reflex"),
         ("brain_sacc", "reflex_sep"),
         ("brain_rule", "brain_sacc"), ("reflex_rule", "reflex"), ("reflex_sep", "reflex")]


def pooled(rows):
    """rows: one row per seed for a controller -> pooled numbers."""
    path = sum(r["worlds"] * r["drones_per_world"] * r["mean_speed_m_s"] * r["T_s"] for r in rows)
    th = np.concatenate([r["tree_hits_per_drone"] for r in rows])
    dh = np.concatenate([r["drone_hits_per_drone"] for r in rows])
    n_s = [r["saccades_per_s"] * r["worlds"] * r["drones_per_world"] * r["T_s"] for r in rows]
    lf = [r["saccade_left_fraction"] for r in rows]
    left = sum(n * f for n, f in zip(n_s, lf) if f is not None)
    pw = {k: np.concatenate([np.array(r["spacing"]["per_world"][k]) for r in rows]) for k in ("h", "s", "hn", "sn")}
    return {"seeds": len(rows), "drones": int(len(th)),
            "tree_contacts_per_100m": round(float(th.sum() / path * 100), 2),
            "drone_contacts_per_100m": round(float(dh.sum() / path * 100), 2),
            "all_contacts_per_100m": round(float((th + dh).sum() / path * 100), 2),
            "drones_without_contact": int(((th + dh) == 0).sum()),
            "saccades_per_s": round(float(sum(n_s) / sum(r["worlds"] * r["drones_per_world"] * r["T_s"] for r in rows)), 3),
            "left_fraction": round(float(left / sum(n_s)), 3) if sum(n_s) else None,
            "median_nn_m": [r["median_nn_m"] for r in rows],
            "coverage_per_world": round(float(np.mean([r["coverage_per_world"] for r in rows])), 3),
            "mean_speed_m_s": round(float(np.mean([r["mean_speed_m_s"] for r in rows])), 3),
            "_pw": pw, "_cw": np.concatenate([r["contacts_per_world"] for r in rows]),
            "_cd": th + dh}


def main():
    fly = json.loads((ROOT / "results" / "kernel" / "pair_corr_v3.json").read_text())["groups"]["control"]
    rng = np.random.default_rng(0)
    out = {}
    for cond in ("w1", "w2"):
        runs = sorted(RES.glob(f"forest_{cond}_s*.json"))
        if not runs:
            continue
        by = {}
        for f in runs:
            for r in json.loads(f.read_text())["rows"]:
                by.setdefault(r["controller"], []).append(r)
        tab = {c: pooled(rr) for c, rr in by.items()}
        for c, t in tab.items():
            pw = t["_pw"]
            lg, lb, n = loss_from_counts(pw["h"].sum(0), pw["s"].sum(0), pw["hn"].sum(0), pw["sn"].sum(0), fly)
            H, Hn = pw["h"].sum(0), pw["hn"].sum(0)
            t["spacing_loss"] = {"g_mse": round(lg, 4), "bearing_mse": round(lb, 4), "total": round(lg + lb, 4), "bins_used": n}
            t["g"] = np.round(H / np.maximum(Hn, 1e-9), 3).tolist()
        paired = {}
        for x, y in PAIRS:
            if x in tab and y in tab and len(tab[x]["_cw"]) == len(tab[y]["_cw"]):
                spx = {"per_world": {k: v.tolist() for k, v in tab[x]["_pw"].items()}}
                spy = {"per_world": {k: v.tolist() for k, v in tab[y]["_pw"].items()}}
                paired[f"{x}_minus_{y}"] = {"contacts_per_world": boot(tab[x]["_cw"] - tab[y]["_cw"], rng),
                                            "contacts_per_drone": boot(tab[x]["_cd"] - tab[y]["_cd"], rng),
                                            "spacing_loss": spacing_loss_boot(spx, spy, fly, rng)}
        primary = None
        need = ["brain_sacc_minus_yoked_brain_sacc", "brain_sacc_minus_rand_sacc", "brain_sacc_minus_brain_sacc_null"]
        if cond == "w1" and all(k in paired for k in need):
            primary = all(paired[k]["contacts_per_world"]["ci95"][1] < 0 for k in need)
        out[cond] = {"runs": [f.name for f in runs],
                     "table": {c: {k: v for k, v in t.items() if not k.startswith("_")} for c, t in tab.items()},
                     "paired": paired, "primary_pass": primary}
        print(f"\n### {cond} ({len(runs)} seeds)")
        print("| Controller | Drones | Tree / 100 m | Drone / 100 m | Clean | Saccades / s | Left | Coverage | Spacing loss |")
        print("|---|---|---|---|---|---|---|---|---|")
        for c, t in tab.items():
            print(f"| {c} | {t['drones']} | {t['tree_contacts_per_100m']} | {t['drone_contacts_per_100m']} | "
                  f"{t['drones_without_contact']} | {t['saccades_per_s']} | {t['left_fraction']} | {t['coverage_per_world']} | "
                  f"{t['spacing_loss']['total']} |")
        for k, v in paired.items():
            print(f"- {k}: contacts/world {v['contacts_per_world']['mean']} {v['contacts_per_world']['ci95']}; "
                  f"spacing loss {v['spacing_loss']['diff']} {v['spacing_loss']['ci95']}")
        if primary is not None:
            print(f"- primary (W1) pass: {primary}")
    (RES / "t3_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

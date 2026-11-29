"""Fleet: planar forest and Gazebo.

Computed directly from results/t3/forest_<cond>_s*.json with the same pooling as t3_summary.py.
(a) Contacts per 100 m per controller, trees and drones stacked.
(b) Paired differences in contacts per world (same forests, same starts), 95% bootstrap CI over worlds:
    brain against yoked, random, shuffled, straight and the reflexes; plus the rule and separation
    add-ons against their base controller.
(c) Pair correlation g(r) of the drones (distance in fly body lengths, 1 BL = --bl_m) against the fly
    control group (pair_corr_v3.json, band as stored).
(d) Spacing loss against the fly control group (g and bearing), 95% bootstrap CI over worlds.
(e) Gazebo forest traversal, kinematic body (results/t4/g4_summary_kinematic.json): tree contacts per 100 m and the share of
    drones that crossed the forest without contact.

  envs/core/Scripts/python.exe -I tools/fig/swarm.py [--cond w1]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))
from common import FLY, RES, W2, boot_mean, ctrl_style, forest, load, not_run, panel, plt, save, short, style  # noqa: E402

ORDER = ["straight", "reflex", "reflex_sep", "reflex_rule", "brain_sacc", "brain_rule", "yoked_brain_sacc", "rand_sacc", "brain_sacc_null"]
PAIRS = [("brain_sacc", "yoked_brain_sacc"), ("brain_sacc", "rand_sacc"), ("brain_sacc", "brain_sacc_null"),
         ("brain_sacc", "straight"), ("brain_sacc", "reflex"), ("brain_rule", "brain_sacc"), ("reflex_rule", "reflex"),
         ("reflex_sep", "reflex")]
G_SHOW = ["straight", "reflex", "reflex_rule", "brain_sacc", "brain_rule"]


def pool(cond):
    from t3_summary import pooled
    files = sorted((RES / "t3").glob(f"forest_{cond}_s*.json"))
    by = {}
    for f in files:
        for r in json.loads(f.read_text())["rows"]:
            by.setdefault(r["controller"], []).append(r)
    return {c: pooled(rr) for c, rr in by.items()}, files


def loss_ci(pw, fly, rng, n=2000):
    from t3_forest import loss_from_counts
    W = len(pw["h"])

    def tot(sel):
        lg, lb, _ = loss_from_counts(pw["h"][sel].sum(0), pw["s"][sel].sum(0), pw["hn"][sel].sum(0), pw["sn"][sel].sum(0), fly)
        return lg + lb
    m = tot(np.arange(W))
    bs = np.array([tot(rng.integers(0, W, W)) for _ in range(n)])
    bs = bs[np.isfinite(bs)]
    if not len(bs):
        return m, np.nan, np.nan
    return m, float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def contacts(ax, tab):
    cs = [c for c in ORDER if c in tab]
    for i, c in enumerate(cs):
        col, mk, _ = ctrl_style(c)
        t, d = tab[c]["tree_contacts_per_100m"], tab[c]["drone_contacts_per_100m"]
        ax.bar(i, t, color=col, alpha=0.7, width=0.7, edgecolor=col, lw=0.5)
        ax.bar(i, d, bottom=t, color="white", hatch="////", edgecolor=col, lw=0.5, width=0.7)
    ax.set_xticks(range(len(cs)), [short(c) for c in cs], fontsize=5.5, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Contacts / 100 m")
    ax.bar(0, 0, color="#777777", label="trees")
    ax.bar(0, 0, color="white", hatch="////", edgecolor="#777777", label="drones")
    ax.legend(fontsize=5.5)


def paired(ax, tab, rng):
    items = []
    for x, y in PAIRS:
        if x in tab and y in tab and len(tab[x]["_cw"]) == len(tab[y]["_cw"]):
            m, lo, hi = boot_mean((tab[x]["_cw"] - tab[y]["_cw"]).astype(float), rng)
            items.append((f"{short(x)} - {short(y).lower()}", m, lo, hi))
    if not items:
        return False
    forest(ax, items, "Contacts / world (paired)")
    ax.tick_params(axis="y", labelsize=5.5)
    return True


def g_panel(ax, tab, fly, bl_m):
    r = np.arange(0.1, 3.0, 0.2)                     # bin centres of t3_forest.G_EDGES (0-3 BL, 0.2 BL)
    k = len(r)
    ax.fill_between(r, fly["lo"][:k], fly["hi"][:k], color=FLY, alpha=0.2, lw=0)
    ax.plot(r, fly["g"][:k], color=FLY, lw=1.5, label="Flies (control)")
    for c in G_SHOW:
        if c in tab:
            col, mk, _ = ctrl_style(c)
            H, Hn = np.asarray(tab[c]["_pw"]["h"]).sum(0), np.asarray(tab[c]["_pw"]["hn"]).sum(0)
            g = H / np.maximum(Hn, 1e-9)                                      # pooled as in t3_summary.py
            ok = Hn >= 20                                                     # bins with enough null pairs, as in the loss
            ax.plot(r[ok], g[ok], color=col, marker=mk, ms=2.5, lw=0.8, label=short(c))
    ax.axhline(1, color="#888888", ls="--", lw=0.5)
    ax.set_xlabel(f"Distance (BL; 1 BL = {bl_m} m)")
    ax.set_ylabel("g(r)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=5, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, columnspacing=0.8)


def loss_panel(ax, tab, fly, rng):
    cs = [c for c in ORDER if c in tab]
    for i, c in enumerate(cs):
        m, lo, hi = loss_ci({k: np.asarray(v) for k, v in tab[c]["_pw"].items()}, fly, rng)
        col, mk, _ = ctrl_style(c)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=3.5, capsize=1.5, lw=0.8)
    ax.set_xticks(range(len(cs)), [short(c) for c in cs], fontsize=5.5, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Spacing loss vs flies")
    ax.set_ylim(bottom=0)


def gazebo(ax, g4):
    by = {}
    for r in g4["runs"]:
        e = by.setdefault(r["kind"], {"tree": [], "clean": 0, "n": 0})
        e["tree"].append(r["tree_contacts_per_100m"])
        e["clean"] += r["drones_clean_and_through"]
        e["n"] += r["drones"]
    cs = [c for c in ORDER if c in by]
    for i, c in enumerate(cs):
        col, mk, _ = ctrl_style(c)
        v = by[c]["tree"]
        ax.bar(i, np.mean(v), color=col, alpha=0.6, width=0.7)
        ax.plot(np.full(len(v), i), v, mk, color="black", ms=2.5, mfc="none", mew=0.6)
        ax.text(i, np.mean(v), f"{by[c]['clean']}/{by[c]['n']}", ha="center", va="bottom", fontsize=5)
    ax.set_xticks(range(len(cs)), [short(c) for c in cs], fontsize=5.5, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Tree contacts / 100 m")
    ax.text(0.02, 0.98, "label: drones clean and through", transform=ax.transAxes, fontsize=5, va="top")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="w1", help="forest_<cond>_s*.json")
    ap.add_argument("--bl_m", type=float, default=0.4)
    a = ap.parse_args()
    style()
    rng = np.random.default_rng(0)
    fly = load("kernel/pair_corr_v3.json")["groups"]["control"]
    fig, axs = plt.subplots(1, 5, figsize=(W2, 2.4), layout="constrained", gridspec_kw={"width_ratios": [1, 1.25, 1.1, 1, 0.9]})
    tab, files = pool(a.cond)
    used = list(files) + [RES / "kernel/pair_corr_v3.json"]
    if tab:
        contacts(axs[0], tab)
        if not paired(axs[1], tab, rng):
            not_run(axs[1], "paired controllers")
        g_panel(axs[2], tab, fly, a.bl_m)
        loss_panel(axs[3], tab, fly, rng)
    else:
        for ax in axs[:4]:
            not_run(ax, f"forest_{a.cond}_s*.json")
    n = f"{len(files)} seed{'s' if len(files) != 1 else ''}"
    panel(axs[0], "a", f"Contacts ({n})")
    panel(axs[1], "b", "Paired")
    panel(axs[2], "c", "Spacing")
    panel(axs[3], "d", "Spacing loss")
    g4 = load("t4/g4_summary_kinematic.json")
    if g4 and g4.get("runs"):
        gazebo(axs[4], g4)
        used.append(RES / "t4/g4_summary_kinematic.json")
    else:
        not_run(axs[4], "g4_summary_kinematic.json (G4)")
    panel(axs[4], "e", "Gazebo forest")
    save(fig, f"swarm{'' if a.cond == 'w1' else '_' + a.cond}", used,
         {"cond": a.cond, "a": "pooled contacts/100 m; hatched = drone-drone",
          "b": "paired contacts per world, 95% bootstrap CI over worlds",
          "c": "pooled g(r) over worlds and seeds; bins with >= 20 null pairs; fly band as stored",
          "d": "g + bearing MSE vs fly control group, 95% bootstrap CI over worlds",
          "e": "G4 runs pooled by controller; dots = forests"})


if __name__ == "__main__":
    main()

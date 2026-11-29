"""Held-out split for MABe22 fly groups (split-by-session rule,,).

The training file stores no session or video id, and the audit (mabe_audit.py) found no cue
that recovers one:
  * fly-size signatures (sorted per-fly median body length): clips that provably continue each
    other (the next clip starts where the last ended, mean fly offset < 0.5 mm; 7 pairs) differ
    by 0.014-0.050 mm, more than the median nearest distance between unrelated clips (0.016 mm);
  * arena geometry is normalised (coordinates centred, radius ~24 mm); image contrast differs
    within continuing pairs by up to 1.3 SD of the population.
So a clip-level random split may put clips of one video on both sides. The leak-free split
available is by genotype: control-genotype clips (sequence label 'control' = 1, 48 clips) come
from different flies and videos than the rest. That is also a strain hold-out.

Splits written to results/mabe/split.csv:
  test_control  control label >= 0.5 (held-out genotype; primary evaluation)
  val           15 % of the remaining clips, continuity-linked clips kept together
                (may share videos with train; model selection only)
  train         the rest
The signature-cluster sweep is kept in the summary as the negative evidence.

  envs/core/Scripts/python.exe -I tools/exp/mabe_split.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def union(n, links):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in links:
        parent[find(i)] = find(j)
    return np.array([find(i) for i in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val_frac", type=float, default=0.15)
    a = ap.parse_args()
    d = pd.read_csv(ROOT / "results" / "mabe" / "sessions.csv")
    n = len(d)
    sigs = [np.array([float(v) for v in s.split(";")]) for s in d["signature"]]
    links = [(i, int(j)) for i, j in enumerate(d["next_seq_guess"]) if j >= 0]
    link_sig = [round(float(np.mean(np.abs(sigs[i] - sigs[j]))), 4) for i, j in links]
    sweep = {}
    for t in (0.008, 0.010, 0.012, 0.015, 0.020):
        lk = [(i, j) for i in range(n) for j in range(i + 1, n)
              if d.flies[i] == d.flies[j] and np.mean(np.abs(sigs[i] - sigs[j])) < t]
        g = np.unique(union(n, lk), return_counts=True)[1]
        sweep[str(t)] = {"groups": int(len(g)), "largest": int(g.max()),
                         "continuity_pairs_joined": int(sum(np.mean(np.abs(sigs[i] - sigs[j])) < t for i, j in links))}
    ctl = d["label_control"].fillna(0.0).to_numpy() >= 0.5
    grp = union(n, links)
    rng = np.random.default_rng(a.seed)
    rest_groups = np.unique(grp[~ctl])
    rng.shuffle(rest_groups)
    split = np.where(ctl, "test_control", "train").astype(object)
    target = a.val_frac * (~ctl).sum()
    taken = 0
    for gidx in rest_groups:
        if taken >= target:
            break
        m = (grp == gidx) & ~ctl
        split[m] = "val"
        taken += int(m.sum())
    d["group"] = grp
    d["split"] = split
    d[["seq", "flies", "group", "split", "label_control"]].to_csv(ROOT / "results" / "mabe" / "split.csv", index=False)
    summ = {"rule": "hold out the control genotype; val = continuity-grouped random 15% of the rest",
            "clips": {s: int((d["split"] == s).sum()) for s in ("train", "val", "test_control")},
            "flies_9_vs_10": {s: [int(((d["split"] == s) & (d["flies"] == k)).sum()) for k in (9, 10)]
                              for s in ("train", "val", "test_control")},
            "continuity_pairs": [[int(i), int(j)] for i, j in links], "continuity_pair_signature_dist_mm": link_sig,
            "signature_cluster_sweep_negative_evidence": sweep}
    (ROOT / "results" / "mabe" / "split_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

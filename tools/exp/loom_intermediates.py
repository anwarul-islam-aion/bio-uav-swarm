"""S5 preparation: which cell types carry the loom -> DNp03 drive in two synaptic steps?

For each side s, the same-side two-hop signed path strength through intermediate neuron k is
first_s[k] * last_s[k], where first_s[k] = signed synapses from the loom write-in groups of side s
(LPLC1 + LPLC4 + LC4) onto k and last_s[k] = signed synapses from k onto DNp03 of side s.
Contributions are summed per cell type over both sides. Write-in neurons themselves are excluded
(they are driven directly). Positive = excitatory chain (or disinhibition). The top types by positive
contribution are the S5 lesion candidates. Writes results/stageA/loom_intermediates.json.

  envs/core/Scripts/python.exe -I tools/exp/loom_intermediates.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from netsim.graph import MCNS, load_male_cns  # noqa: E402

LOOM = ["LPLC1", "LPLC4", "LC4"]


def main():
    el = load_male_cns(True)
    ann = pd.read_feather(MCNS / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
                          columns=["bodyId", "type", "somaSide", "rootSide"]).set_index("bodyId").reindex(el.ids)
    typ = ann["type"].fillna("").to_numpy()
    side = ann["somaSide"].fillna(ann["rootSide"]).fillna("?").to_numpy()
    W = sp.csr_matrix((el.weight.astype(np.float64), (el.pre, el.post)), shape=(el.n, el.n))
    is_loom = np.isin(typ, LOOM)
    contrib = np.zeros(el.n)
    per_side = {}
    for s in "LR":
        src = np.flatnonzero(is_loom & (side == s))
        dn = np.flatnonzero((typ == "DNp03") & (side == s))
        first = np.asarray(W[src, :].sum(0)).ravel()
        last = np.asarray(W[:, dn].sum(1)).ravel()
        c = first * last
        c[is_loom] = 0.0
        per_side[s] = c
        contrib += c
    df = pd.DataFrame({"type": typ, "side": side, "c": contrib, "cL": per_side["L"], "cR": per_side["R"]})
    df = df[(df.c != 0) & (df.type != "")]
    g = df.groupby("type").agg(total=("c", "sum"), left=("cL", "sum"), right=("cR", "sum"),
                               neurons=("c", "size")).sort_values("total", ascending=False)
    pos_total = float(df.c[df.c > 0].sum())
    top = g[g.total > 0].head(15)
    out = {"positive_two_hop_total": pos_total,
           "negative_two_hop_total": float(df.c[df.c < 0].sum()),
           "untyped_positive_share": None,
           "top_types": [{"type": t, "share_of_positive": round(float(r.total / pos_total), 4),
                          "two_hop": float(r.total), "left": float(r.left), "right": float(r.right),
                          "neurons_on_path": int(r.neurons)} for t, r in top.iterrows()],
           "most_negative_types": [{"type": t, "two_hop": float(r.total)} for t, r in g.tail(5).iterrows()]}
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "stageA" / "loom_intermediates.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

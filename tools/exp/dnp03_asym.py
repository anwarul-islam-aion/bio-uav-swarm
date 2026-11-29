"""Structural check for the right-turn bias of the stage A brain: is the loom -> DNp03 pathway
left-right asymmetric in the male CNS (significant-only graph)?

Per side: neuron counts of the write-in groups (LPLC1, LPLC4, LC4; H2; HSE/HSN/HSS) and of DNp03;
direct signed synapses from each loom group (per side) onto DNp03_L / DNp03_R; total excitatory and
inhibitory input onto DNp03 per side; two-hop signed paths loom(side) -> any -> DNp03(side)
(sum over intermediates of w1 * w2). Writes results/stageA/dnp03_asymmetry.json.

  envs/core/Scripts/python.exe -I tools/exp/dnp03_asym.py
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


def main():
    el = load_male_cns(True)
    ann = pd.read_feather(MCNS / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
                          columns=["bodyId", "type", "somaSide", "rootSide"]).set_index("bodyId").reindex(el.ids)
    typ = ann["type"].fillna("").to_numpy()
    side = ann["somaSide"].fillna(ann["rootSide"]).fillna("?").to_numpy()
    pick = lambda types, s: np.flatnonzero(np.isin(typ, types) & (side == s))  # noqa: E731
    W = sp.csr_matrix((el.weight.astype(np.float64), (el.pre, el.post)), shape=(el.n, el.n))   # row = pre
    out = {"counts": {}, "direct": {}, "input_to_DNp03": {}, "two_hop": {}}
    groups = {"LPLC1": ["LPLC1"], "LPLC4": ["LPLC4"], "LC4": ["LC4"], "loom_all": ["LPLC1", "LPLC4", "LC4"],
              "H2": ["H2"], "HS": ["HSE", "HSN", "HSS"], "DNp03": ["DNp03"]}
    for g, t in groups.items():
        out["counts"][g] = {s: int(len(pick(t, s))) for s in "LR"}
    dn = {s: pick(["DNp03"], s) for s in "LR"}
    for s_dn in "LR":
        col = W[:, dn[s_dn]].sum(1).A.ravel()                          # input per presynaptic neuron
        out["input_to_DNp03"][s_dn] = {"excitatory_synapses": float(col[col > 0].sum()),
                                       "inhibitory_synapses": float(-col[col < 0].sum()),
                                       "presynaptic_neurons": int((col != 0).sum())}
        for g in ("LPLC1", "LPLC4", "LC4", "loom_all"):
            for s_in in "LR":
                key = f"{g}_{s_in}->DNp03_{s_dn}"
                out["direct"][key] = float(col[pick(groups[g], s_in)].sum())
        # two-hop: loom(side) -> k -> DNp03(side)
        for s_in in "LR":
            src = pick(groups["loom_all"], s_in)
            first = np.asarray(W[src, :].sum(0)).ravel()               # loom -> k
            out["two_hop"][f"loom_{s_in}->*->DNp03_{s_dn}"] = float((first * col).sum())
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "stageA" / "dnp03_asymmetry.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

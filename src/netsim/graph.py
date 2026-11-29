"""Load connectome edge lists into the (pre, post, signed weight) form used by netsim.

Two sources:
  * FlyWire v630/v783 as packaged by Shiu et al. (repos/Drosophila_brain_model):
    signed counts are already in column 'Excitatory x Connectivity'.
  * Male CNS v1.0 flat connectome (data/male_cns/v1.0): body_pre, body_post, weight;
    sign from the neurotransmitter table (consensus_nt; gaba and glutamate inhibitory,
    as in Shiu 2024 and Habib 2026). Neuron set = bodies with a superclass annotation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SHIU = ROOT / "repos" / "Drosophila_brain_model"
MCNS = ROOT / "data" / "male_cns" / "v1.0"
INHIBITORY_NT = {"gaba", "glutamate"}


@dataclass
class EdgeList:
    name: str
    ids: np.ndarray            # external body/root ID for each index 0..n-1
    pre: np.ndarray            # int64 indices
    post: np.ndarray
    weight: np.ndarray         # signed synapse count (float32)
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.ids)

    def index_of(self, ext_ids) -> np.ndarray:
        lut = pd.Series(np.arange(self.n), index=self.ids)
        return lut.reindex(list(ext_ids)).dropna().astype(np.int64).to_numpy()

    def threshold(self, k: int, protect: np.ndarray | None = None) -> "EdgeList":
        """Keep edges with |count| >= k; edges flagged in `protect` (bool per edge) are kept regardless."""
        keep = np.abs(self.weight) >= k
        if protect is not None:
            keep |= protect
        return EdgeList(f"{self.name}_k{k}", self.ids, self.pre[keep], self.post[keep],
                        self.weight[keep], dict(self.meta, threshold=k))


def load_flywire(version: str = "783") -> EdgeList:
    comp, con = {"630": ("2023_03_23_completeness_630_final.csv", "2023_03_23_connectivity_630_final.parquet"),
                 "783": ("Completeness_783.csv", "Connectivity_783.parquet")}[version]
    ids = pd.read_csv(SHIU / comp, index_col=0).index.to_numpy()
    df = pd.read_parquet(SHIU / con, columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    return EdgeList(f"flywire{version}", ids, df["Presynaptic_Index"].to_numpy(np.int64),
                    df["Postsynaptic_Index"].to_numpy(np.int64),
                    df["Excitatory x Connectivity"].to_numpy(np.float32), {"source": str(SHIU / con)})


def iter_edges_within(path: Path, ids_sorted: np.ndarray, chunk: int = 8_000_000):
    """Stream a (body_pre, body_post, weight) feather file in chunks; yield (pre_idx, post_idx,
    weight, rows_in_chunk) for edges whose both ends are in ids_sorted. Memory ~ one chunk."""
    import pyarrow.feather as pf
    tab = pf.read_table(path, columns=["body_pre", "body_post", "weight"], memory_map=True)
    n = len(ids_sorted)
    for b in tab.to_batches(max_chunksize=chunk):
        pre = b.column(0).to_numpy()
        post = b.column(1).to_numpy()
        w = b.column(2).to_numpy()
        ip = np.minimum(np.searchsorted(ids_sorted, pre), n - 1)
        iq = np.minimum(np.searchsorted(ids_sorted, post), n - 1)
        ok = (ids_sorted[ip] == pre) & (ids_sorted[iq] == post)
        yield ip[ok], iq[ok], w[ok], len(pre)


def load_male_cns(significant_only: bool = True, require_superclass: bool = True) -> EdgeList:
    t0 = time.time()
    wf = "connectome-weights-male-cns-v1.0-minconf-0.5" + ("-significant-only" if significant_only else "") + ".feather"
    ann = pd.read_feather(MCNS / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
                          columns=["bodyId", "type", "superclass", "class", "status"])
    nt = pd.read_feather(MCNS / "body-neurotransmitters-male-cns-v1.0.feather", columns=["body", "consensus_nt"])
    if require_superclass:
        ann = ann[ann["superclass"].notna()]
    ids = np.sort(ann["bodyId"].to_numpy(np.int64))
    parts, rows = [], 0
    for ip, iq, w, nrow in iter_edges_within(MCNS / wf, ids):
        parts.append((ip, iq, w.astype(np.int32)))
        rows += nrow
    pre = np.concatenate([p[0] for p in parts]).astype(np.int64)
    post = np.concatenate([p[1] for p in parts]).astype(np.int64)
    count = np.concatenate([p[2] for p in parts])
    del parts
    ntm = nt.set_index("body")["consensus_nt"].reindex(ids)
    sign_ids = np.where(ntm.str.lower().isin(INHIBITORY_NT).to_numpy(), -1.0, 1.0)
    sign = sign_ids[pre]
    meta = {
        "source": str(MCNS / wf), "load_s": round(time.time() - t0, 1),
        "rows_in_file": int(rows), "neurons": int(len(ids)), "edges": int(len(pre)),
        "synapses_in_graph": int(count.sum()),
        "nt_missing": int(ntm.isna().sum()), "inhibitory_neurons": int((sign_ids < 0).sum()),
    }
    return EdgeList("malecns" + ("_sig" if significant_only else "_all"), ids, pre, post,
                    (count * sign).astype(np.float32), meta)


def shuffle_targets(el: EdgeList, seed: int = 0, within: np.ndarray | None = None) -> EdgeList:
    """Degree-preserving null: permute the postsynaptic end of every edge.

    Keeps each neuron's out-degree, in-degree, total input/output synapse counts and its
    sign (signs belong to the presynaptic neuron), but destroys who-connects-to-whom.
    `within`: optional bool per edge; only those edges are shuffled (e.g. one circuit).
    Duplicate edges and self-loops may appear; they are kept (stated in the methods).
    """
    rng = np.random.default_rng(seed)
    post = el.post.copy()
    sel = np.arange(len(post)) if within is None else np.flatnonzero(within)
    post[sel] = post[sel][rng.permutation(len(sel))]
    return EdgeList(f"{el.name}_shuf{seed}", el.ids, el.pre, post, el.weight,
                    dict(el.meta, null="post-permutation", null_seed=seed))


def male_cns_w_syn(base: float = 0.275, el: EdgeList | None = None) -> float:
    """Density-matched w_syn (Habib 2026): scale FlyWire's 0.275 mV by mean synapses per neuron.

    FlyWire v783 (Shiu package): 54,492,922 synapses / 138,639 neurons.
    Male CNS: from the loaded graph if given, else Habib's 124,025,046 / 165,122.
    """
    fw = 54492922 / 138639
    if el is None:
        mc = 124025046 / 165122
    else:
        mc = float(np.abs(el.weight).sum()) / el.n
    return base * fw / mc

"""audit of the MABe22 fly-group training file (data/mabe22/fly_group_train.npy).

File layout (read from the pickle opcodes, then confirmed on load):
  keypoint_vocabulary  48 names; each sequence's 'keypoints' is (T, flies, 24, 2) float32, i.e.
                       those 48 values as 24 pairs. Pair 19 = (x_mm, y_mm), 20 = (cos_ori, sin_ori),
                       21 = (maj_ax_mm, min_ax_mm), 23 = (img_contrast, min_fg_dist); pairs 0-18
                       are body points (wings in px, the rest in mm).
  vocabulary           the task labels
  sequences            {sequence_id: {'keypoints': ..., other keys}}
Loaded through flydata.safe_npy (allow-listed unpickler, no arbitrary code).

Reports: structure, frames and flies per sequence, missing data, speed, identity-switch
candidates ( QC: a centre jump of more than 2 body lengths in one frame), nearest-neighbour
distance in body lengths, bearing of the nearest neighbour relative to the focal heading, label
coverage, and two session-recovery checks for the split-by-session rule (no session id is stored):
  (a) fly-size signature: sorted median body lengths of the flies in a sequence; clips of the same
      video share their flies, so near-identical signatures mark one session;
  (b) continuity: sequence j starts where sequence i ended (fly positions within 0.5 mm).
Writes results/mabe/audit.json and results/mabe/sessions.csv.

  envs/core/Scripts/python.exe -I tools/exp/mabe_audit.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from flydata.safe_npy import load_npy  # noqa: E402

FPS = 150.0                                   # MABe22 fly videos (stated in the dataset description)
P_XY, P_ORI, P_AX, P_MISC = 19, 20, 21, 23


def describe(x, depth=0, maxd=2):
    if isinstance(x, dict):
        keys = list(x)
        d = {"type": "dict", "n_keys": len(keys), "first_keys": [str(k) for k in keys[:6]]}
        if depth < maxd and keys:
            d["first_value"] = describe(x[keys[0]], depth + 1, maxd)
        return d
    if isinstance(x, (list, tuple)):
        return {"type": type(x).__name__, "len": len(x)}
    if isinstance(x, np.ndarray):
        return {"type": "ndarray", "shape": list(x.shape), "dtype": str(x.dtype)}
    return {"type": type(x).__name__, "value": str(x)[:80]}


def main():
    path = ROOT / "data" / "mabe22" / "fly_group_train.npy"
    d = load_npy(path)
    out = {"file": str(path.relative_to(ROOT)), "structure": describe(d)}
    vocab = [tuple(str(x) for x in v) for v in d.get("keypoint_vocabulary", [])]   # 24 (name_x, name_y) pairs
    out["keypoint_vocabulary"] = [list(v) for v in vocab]
    out["label_vocabulary"] = [str(v) for v in d.get("vocabulary", [])]
    assert vocab[P_XY][0] == "x_mm" and vocab[P_ORI][0] == "cos_ori" and vocab[P_AX][0] == "maj_ax_mm", vocab[18:22]
    seqs = d["sequences"]
    ids = list(seqs)
    out["n_sequences"] = len(ids)
    out["sequence_keys"] = sorted({k for i in ids for k in seqs[i]})
    first = seqs[ids[0]]
    out["first_sequence"] = {k: describe(v) for k, v in first.items()}
    rows, label_frac = [], {}
    frames, nflies, nan_frac, speed_med, jumps, nfr = [], [], [], [], 0, 0
    nn_d, nn_b, body_len, arena_r = [], [], [], []
    starts, ends = [], []
    for si, sid in enumerate(ids):
        s = seqs[sid]
        k = np.asarray(s["keypoints"], dtype=np.float64)          # (T, F, 24, 2)
        T, F = k.shape[:2]
        X, Y = k[:, :, P_XY, 0], k[:, :, P_XY, 1]
        C, S = k[:, :, P_ORI, 0], k[:, :, P_ORI, 1]
        L = k[:, :, P_AX, 0]
        present = np.isfinite(X).mean(0) > 0.5                    # flies present most of the clip
        frames.append(T); nflies.append(int(present.sum()))
        nan_frac.append(float(np.isnan(X[:, present]).mean()) if present.any() else 1.0)
        bl = float(np.nanmedian(L[:, present])) if present.any() else np.nan
        body_len.append(bl)
        step = np.hypot(np.diff(X, axis=0), np.diff(Y, axis=0))   # (T-1, F) mm per frame
        speed_med.append(float(np.nanmedian(step)) * FPS)
        jumps += int(np.nansum(step > 2.0 * bl)); nfr += int(np.isfinite(step).sum())
        r = np.hypot(X - np.nanmedian(X), Y - np.nanmedian(Y))
        arena_r.append(float(np.nanquantile(r, 0.99)))
        for t in range(0, T, 15):                                  # 10 Hz subsample
            ok = np.isfinite(X[t]) & np.isfinite(C[t])
            if ok.sum() < 2:
                continue
            P = np.column_stack([X[t, ok], Y[t, ok]])
            H = np.arctan2(S[t, ok], C[t, ok])
            D = np.linalg.norm(P[:, None] - P[None], axis=-1)
            np.fill_diagonal(D, np.inf)
            j = D.argmin(1)
            rel = P[j] - P
            b = np.arctan2(rel[:, 1], rel[:, 0]) - H
            nn_d.extend((D[np.arange(len(P)), j] / bl).tolist())
            nn_b.extend(((b + np.pi) % (2 * np.pi) - np.pi).tolist())
        sig = np.sort(np.nanmedian(L[:, present], axis=0)) if present.any() else np.zeros(0)
        lab = {}
        if "annotations" in s:
            A = np.asarray(s["annotations"], dtype=np.float64)
            A2 = A.reshape(A.shape[0], -1) if A.ndim > 1 else A[None]
            for li, name in enumerate(out["label_vocabulary"][:A2.shape[0]]):
                fin = np.isfinite(A2[li])
                lab[name] = float(np.nanmean(A2[li])) if fin.any() else None
                label_frac.setdefault(name, []).append(float(fin.mean()))
        rows.append({"seq": str(sid), "frames": T, "flies": int(present.sum()), "body_len_mm": round(bl, 4),
                     "signature": ";".join(f"{v:.4f}" for v in sig),
                     **{f"label_{n}": (None if v is None else round(v, 4)) for n, v in lab.items()}})
        starts.append(np.column_stack([X[0], Y[0]])); ends.append(np.column_stack([X[-1], Y[-1]]))
    # (a) fly-size signatures: mean |difference| of sorted vectors (same fly count only)
    n = len(ids)
    sigs = [np.array([float(v) for v in r["signature"].split(";")]) if r["signature"] else np.zeros(0) for r in rows]
    best = np.full(n, np.inf)
    match = np.full(n, -1)
    for i in range(n):
        for j in range(n):
            if i != j and len(sigs[i]) == len(sigs[j]) and len(sigs[i]):
                dd = float(np.mean(np.abs(sigs[i] - sigs[j])))
                if dd < best[i]:
                    best[i], match[i] = dd, j
    # (b) continuity: j starts where i ended
    follow = np.full(n, -1)
    fdist = np.full(n, np.inf)
    for i in range(n):
        e = ends[i][np.all(np.isfinite(ends[i]), 1)]
        if not len(e):
            continue
        for j in range(n):
            if i == j:
                continue
            st = starts[j][np.all(np.isfinite(starts[j]), 1)]
            if len(st) != len(e):
                continue
            dd = float(np.mean(np.min(np.linalg.norm(e[:, None] - st[None], axis=-1), axis=1)))
            if dd < fdist[i]:
                fdist[i], follow[i] = dd, j
    for i, r in enumerate(rows):
        r.update({"sig_nearest": int(match[i]), "sig_dist_mm": round(float(best[i]), 5),
                  "next_seq_guess": int(follow[i]) if fdist[i] < 0.5 else -1, "next_dist_mm": round(float(fdist[i]), 4)})
    # union-find over continuity links -> session estimate
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in range(n):
        if fdist[i] < 0.5:
            parent[find(i)] = find(int(follow[i]))
    sess = [find(i) for i in range(n)]
    for i, r in enumerate(rows):
        r["session_by_continuity"] = int(sess[i])
    out.update({
        "frames_per_sequence": {"min": int(min(frames)), "median": float(np.median(frames)), "max": int(max(frames))},
        "flies_present_per_sequence": {"min": int(min(nflies)), "median": float(np.median(nflies)), "max": int(max(nflies))},
        "assumed_fps": FPS,
        "nan_fraction_xy": {"median": float(np.median(nan_frac)), "max": float(np.max(nan_frac))},
        "median_speed_mm_s": {"p10": float(np.quantile(speed_med, .1)), "p50": float(np.median(speed_med)), "p90": float(np.quantile(speed_med, .9))},
        "body_length_mm": {"p10": float(np.nanquantile(body_len, .1)), "p50": float(np.nanmedian(body_len)), "p90": float(np.nanquantile(body_len, .9))},
        "arena_radius_p99_mm": {"p50": float(np.median(arena_r)), "max": float(np.max(arena_r))},
        "identity_jump_rate_per_fly_frame": jumps / max(nfr, 1), "identity_jumps_total": int(jumps),
        "nn_distance_bodylengths": {q: float(np.quantile(nn_d, p)) for q, p in (("p10", .1), ("p50", .5), ("p90", .9))},
        "label_coverage_fraction_mean": {k: float(np.mean(v)) for k, v in label_frac.items()},
        "signature_nearest_dist_mm": {q: float(np.quantile(best[np.isfinite(best)], p)) for q, p in (("p05", .05), ("p25", .25), ("p50", .5), ("p75", .75))},
        "continuity_links_below_0p5mm": int((fdist < 0.5).sum()),
        "sessions_by_continuity": int(len(set(sess))),
    })
    h, _ = np.histogram(nn_b, bins=24, range=(-np.pi, np.pi))
    out["nn_bearing_hist_24bins_from_-180deg"] = h.tolist()
    res = ROOT / "results" / "mabe"
    res.mkdir(parents=True, exist_ok=True)
    (res / "audit.json").write_text(json.dumps(out, indent=1))
    import csv
    with open(res / "sessions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({k: v for k, v in out.items() if k not in ("keypoint_vocabulary", "structure")}, indent=1))


if __name__ == "__main__":
    main()

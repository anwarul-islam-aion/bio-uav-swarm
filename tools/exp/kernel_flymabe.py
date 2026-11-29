"""Fly groups: interaction kernel with a within-genotype, leave-one-video-out hold-out (FlyMABe2022 v3).

MABe22 has no video ids, so earlier versions could only hold out a genotype. FlyMABe2022 v3
(CC-BY, commit c705992f) stores `videoidx`, per-slot trajectory `ids`, genotype super-classes
and `BadTracking`. This script uses test1_v3.npz on its own (never mixed with MABe22: same flies).

Design, fixed before looking at the data:
  tracks     centre = mean of left/right front thorax and base_thorax keypoints; heading = tip of
             abdomen -> antennae midpoint; body length = per-video median of that distance;
             arena radius per video = 99.9th percentile of centre radius + 0.5 body length.
  samples    kernel_fit.track_samples (same features, 100 ms horizon, 10 s shifted-partner null),
             frames with BadTracking = 1 dropped, same trajectory id at t-H, t, t+H.
  primary    turn outcome, encounter samples (nearest neighbour < 2 BL), group = super-class
             'control' if it has >= 3 videos in test1, else the super-class with most videos;
             leave-one-video-out within the group; ridge alpha fixed at 1e4; statistic = pooled
             held-out MSE(shifted null) - MSE(kernel), 95 % CI from a bootstrap over videos.
  secondary  all samples; speed outcome; transfer (fit on videos outside the group, test on it).
Writes results/kernel/flymabe_v2.json.

  envs/core/Scripts/python.exe -I tools/exp/kernel_flymabe.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flydata.npz_mmap import open_npz  # noqa: E402
from kernel_fit import predict, ridge, track_samples  # noqa: E402

ALPHA = 1e4
SUPER = slice(77, 85)


def runs(videoidx, frames):
    """Contiguous (start, stop, video) runs: same video and consecutive frame numbers."""
    v = videoidx[:, 0].astype(np.int64)
    f = frames[:, 0].astype(np.int64) if frames.ndim == 2 else frames.astype(np.int64)
    brk = np.flatnonzero((np.diff(v) != 0) | (np.diff(f) != 1)) + 1
    starts = np.r_[0, brk]
    stops = np.r_[brk, len(v)]
    return [(int(a), int(b), int(v[a])) for a, b in zip(starts, stops)]


def video_tracks(D, kp, a, b):
    X = D["X"]
    get = lambda k: np.asarray(X[kp[k], :, a:b, :], dtype=np.float64)   # noqa: E731  (2, T, F)
    th = (get("left_front_thorax") + get("right_front_thorax") + get("base_thorax")) / 3
    head, tail = get("antennae_midpoint"), get("tip_abdomen")
    ax = head - tail
    psi = np.arctan2(ax[1], ax[0])
    bl = float(np.nanmedian(np.hypot(ax[0], ax[1])))
    bad = np.asarray(D["y"][91, a:b, :]) == 1
    ids = np.asarray(D["ids"][a:b, :])
    return th[0], th[1], psi, bl, ~bad, ids


def main():
    path = ROOT / "data" / "flymabe2022" / "test1_v3.npz"
    D = open_npz(path)
    kp = {str(n): i for i, n in enumerate(np.asarray(D["kpnames"]))}
    cats = [str(c) for c in np.asarray(D["categories"])]
    expdirs = [str(e) for e in np.asarray(D["expdirs"])]
    R = runs(np.asarray(D["videoidx"]), np.asarray(D["frames"]))
    nv = len(expdirs)
    # video-level super-class membership (mean of finite labels over the video's frames)
    member = np.zeros((nv, SUPER.stop - SUPER.start))
    for a, b, v in R:
        lab = np.asarray(D["y"][SUPER, a:b, :], dtype=np.float64)
        with np.errstate(invalid="ignore"):
            m = np.nanmean(lab.reshape(lab.shape[0], -1), axis=1)
        member[v] = np.maximum(member[v], np.nan_to_num(m))
    super_names = cats[SUPER]
    counts = {n: int((member[:, i] >= 0.5).sum()) for i, n in enumerate(super_names)}
    group = "control" if counts.get("control", 0) >= 3 else max(counts, key=counts.get)
    gi = super_names.index(group)
    in_g = member[:, gi] >= 0.5
    print(json.dumps({"videos": nv, "runs": len(R), "superclass_video_counts": counts, "group": group}), flush=True)
    # samples per video for each (outcome, encounter) setting
    settings = {"turn_enc": ("turn", 2.0), "turn_all": ("turn", np.inf), "speed_enc": ("speed", 2.0)}
    samp = {k: {} for k in settings}
    radius = {}
    for a, b, v in R:
        if b - a < 2 * 15 + 1500 + 10:
            continue
        x, y, psi, bl, ok, ids = video_tracks(D, kp, a, b)
        r = np.hypot(x, y)
        radius[v] = float(np.nanquantile(r, 0.999)) + 0.5 * bl
        for name, (outc, enc) in settings.items():
            own, S, Ss, yy = track_samples(x, y, psi, bl, min_speed=0.0, outcome=outc, encounter_bl=enc,
                                           valid=ok, ids=ids, r_arena=radius[v])
            samp[name].setdefault(v, []).append((own, S, Ss, yy))
    out = {"file": str(path.relative_to(ROOT)), "group": group, "group_videos": [expdirs[v] for v in np.flatnonzero(in_g)],
           "superclass_video_counts": counts, "alpha": ALPHA, "results": {}}

    def cat(name, vids, which):
        rows = [c for v in vids for c in samp[name].get(v, [])]
        if not rows:
            return None, None
        own = np.concatenate([c[0] for c in rows])
        yy = np.concatenate([c[3] for c in rows])
        if which == "own":
            return own, yy
        soc = np.concatenate([c[1 if which == "kernel" else 2] for c in rows])
        return np.concatenate([own, soc], 1), yy
    rng = np.random.default_rng(0)
    gvids = [v for v in np.flatnonzero(in_g) if any(v in samp[n] for n in samp)]
    ovids = [v for v in range(nv) if not in_g[v] and any(v in samp[n] for n in samp)]
    for name in settings:
        per_video = {}
        for hv in gvids:                                                   # leave one video out
            tr = [v for v in gvids if v != hv]
            e = {}
            for which in ("own", "shifted_null", "kernel"):
                Xtr, ytr = cat(name, tr, which)
                Xte, yte = cat(name, [hv], which)
                if Xtr is None or Xte is None or len(yte) < 50:
                    e = None
                    break
                e[which] = (predict(ridge(Xtr, ytr, ALPHA), Xte) - yte) ** 2
            if e:
                per_video[hv] = {w: (float(e[w].sum()), len(e[w])) for w in e}
        vids = list(per_video)
        if not vids:
            out["results"][name] = None
            continue
        tot = lambda w, vs: sum(per_video[v][w][0] for v in vs) / sum(per_video[v][w][1] for v in vs)   # noqa: E731
        gain = tot("shifted_null", vids) - tot("kernel", vids)
        boot = []
        for _ in range(5000):
            s = [vids[i] for i in rng.integers(0, len(vids), len(vids))]
            boot.append(tot("shifted_null", s) - tot("kernel", s))
        res = {"lovo_videos": len(vids), "samples": int(sum(per_video[v]["kernel"][1] for v in vids)),
               "mse_gain_kernel_vs_shifted_null": round(gain, 7),
               "ci95": [round(float(np.quantile(boot, .025)), 7), round(float(np.quantile(boot, .975)), 7)],
               "relative_gain": round(gain / tot("shifted_null", vids), 5),
               "videos_kernel_better": int(sum(per_video[v]["kernel"][0] < per_video[v]["shifted_null"][0] for v in vids))}
        # transfer: fit outside the group, test on the group
        e = {}
        for which in ("own", "shifted_null", "kernel"):
            Xtr, ytr = cat(name, ovids, which)
            Xte, yte = cat(name, gvids, which)
            if Xtr is None or Xte is None:
                e = None
                break
            e[which] = float(np.mean((predict(ridge(Xtr, ytr, ALPHA), Xte) - yte) ** 2))
        if e:
            res["transfer_relative_gain"] = round((e["shifted_null"] - e["kernel"]) / e["shifted_null"], 5)
        out["results"][name] = res
        print(json.dumps({name: res}), flush=True)
    res_dir = ROOT / "results" / "kernel"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "flymabe_v2.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

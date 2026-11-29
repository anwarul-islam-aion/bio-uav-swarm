"""Merge chunked stageA_robust.py runs into one suite file.

A suite (lesion, robust) can be run in pieces with --only <condition names> --tag <tag>_c<i>, so that no
single GPU run is long. Every piece uses the same seed and agents per condition, so the conditions stay
paired by agent across pieces (tiled fields, gusts, noise and respawn streams). This script concatenates
the rows and recomputes the paired comparisons exactly as stageA_robust.py does for an unsplit run.

  envs/core/Scripts/python.exe tools/exp/merge_suite.py --suite lesion --tags t1_c0,t1_c1,t1_c2,t1_c3 --out_tag t1
Writes results/stageA/<suite>_<out_tag>.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageA_robust import REF, SUITES, compare  # noqa: E402

RES = ROOT / "results" / "stageA"
SAME = ("agents", "blocks", "T", "posts", "gust", "seed", "loom_gain", "side_gain", "reflex_thr", "ctrls")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=list(SUITES), required=True)
    ap.add_argument("--tags", required=True, help="comma list of chunk tags")
    ap.add_argument("--out_tag", required=True)
    ap.add_argument("--partial", action="store_true", help="allow missing conditions")
    a = ap.parse_args()
    rows, args0, seen = [], None, set()
    for t in a.tags.split(","):
        d = json.loads((RES / f"{a.suite}_{t}.json").read_text())
        if "paired" not in d:
            raise SystemExit(f"{a.suite}_{t}.json is not finished (no paired block)")
        if args0 is None:
            args0 = d["args"]
        diff = [k for k in SAME if d["args"].get(k) != args0.get(k)]
        if diff:
            raise SystemExit(f"{a.suite}_{t}.json was run with other settings: {diff}")
        for r in d["rows"]:
            key = (r["condition"], r["controller"])
            if key in seen:
                raise SystemExit(f"duplicate {key} in {t}")
            seen.add(key)
            rows.append(r)
    want = [c["name"] for c in SUITES[a.suite]]
    have = {c for c, _ in seen}
    missing = [c for c in want if c not in have]
    if missing and not a.partial:
        raise SystemExit(f"missing conditions: {missing} (use --partial to merge anyway)")
    order = {c: i for i, c in enumerate(want)}
    rows.sort(key=lambda r: order.get(r["condition"], 999))          # stable: keeps the controller order
    comp = compare(rows, REF[a.suite])
    out = RES / f"{a.suite}_{a.out_tag}.json"
    out.write_text(json.dumps({"suite": a.suite, "args": {**args0, "only": "", "tag": a.out_tag, "merged_from": a.tags.split(",")},
                               "rows": rows, "paired": comp}, indent=1))
    print(f"{out.name}: {len(rows)} rows, {len(have)} conditions, {len(comp)} paired comparisons"
          + (f", missing {missing}" if missing else ""))


if __name__ == "__main__":
    main()

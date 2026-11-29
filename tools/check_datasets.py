"""Read metadata (size, licence, date, title) for candidate datasets and repos from their public APIs.

python tools/check_datasets.py  -> docs/datasets_meta.json and a compact printout
"""
import json
import pathlib
import time
import urllib.parse

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"
UA = {"User-Agent": "Mozilla/5.0 (research dataset audit; academic use)"}

ZENODO = {
    "10676866": "FlyWire FAFB v783 connectivity",
    "3840765": "Klibaite paired flies synchronize",
    "6554321": "Romano social aggregation",
    "18801093": "male CNS (link 1)",
    "17632973": "male CNS (link 2)",
    "20818141": "male CNS (link 3)",
    "23151592": "adfly-connectome MaleCNS LIF",
    "17902132": "bio-inspired flocking drones",
    "21263275": "BIOSEED connectome scaffold",
    "14827782": "escape circuit aging",
}
DRYAD = {
    "10.5061/dryad.ttdz08m60": "Sato 2025 DGRP trajectories",
    "10.5061/dryad.dfn2z35gd": "Kohlmeier 2026 field aggregation",
    "10.5061/dryad.n9m02": "Dryad n9m02",
}
HF = ["kristinbranson/FlyMABe2022"]
CALTECH = ["8kdn3-95j37"]
GITHUB = [
    "TuragaLab/flyvis", "TuragaLab/flybody", "TuragaLab/FlySuite", "TuragaLab/flysim_tutorials", "NeLy-EPFL/flygym",
    "philshiu/Drosophila_brain_model", "Excess-Lab/Fly-Sim", "taehojo/adfly-connectome", "flyconnectome/2025malecns",
    "THU-NeuroML/FlyControl", "Scophield/drosophila-fault-injection", "tau-intelligence/MuJoCo-drones-gym",
    "learnsyslab/crazyflow", "utiasDSL/gym-pybullet-drones", "isaac-sim/IsaacLab", "btx0424/OmniDrones",
    "AndrewUlmer/MABe", "XuelongSun/I2Bot", "alexgarciaduran/flynet-robustness", "connectome-neuprint/neuprint-python",
    "navis-org/navis", "CAVEconnectome/CAVEclient", "Kisame76/drosophila-brain-mlx", "AllMites/neuroplasticfly",
    "kristinbranson/JAABA", "talmo/sleap", "brian-team/brian2", "google-deepmind/mujoco_playground",
    "PX4/PX4-Autopilot", "microsoft/AirSim", "Genesis-Embodied-AI/Genesis", "NeLy-EPFL/NeuroMechFly",
]


def get(url, **kw):
    try:
        r = requests.get(url, headers=UA, timeout=40, **kw)
        return r if r.status_code == 200 else None
    except requests.RequestException:
        return None


def gb(n):
    return round((n or 0) / 1e9, 2)


def main():
    OUT.mkdir(exist_ok=True)
    res = {"zenodo": {}, "dryad": {}, "hf": {}, "caltech": {}, "github": {}}
    for rid, label in ZENODO.items():
        r = get(f"https://zenodo.org/api/records/{rid}")
        if not r:
            res["zenodo"][rid] = {"label": label, "error": "not reachable"}
            continue
        j = r.json()
        md = j.get("metadata", {})
        files = j.get("files", [])
        res["zenodo"][rid] = {"label": label, "title": md.get("title"), "date": md.get("publication_date"),
                              "version": md.get("version"), "license": (md.get("license") or {}).get("id"),
                              "n_files": len(files), "size_gb": gb(sum(f.get("size", 0) for f in files)),
                              "biggest": sorted(((f.get("key"), gb(f.get("size"))) for f in files), key=lambda x: -x[1])[:4]}
        time.sleep(0.3)
    for doi, label in DRYAD.items():
        r = get("https://datadryad.org/api/v2/datasets/" + urllib.parse.quote("doi:" + doi, safe=""))
        if not r:
            res["dryad"][doi] = {"label": label, "error": "not reachable"}
            continue
        j = r.json()
        res["dryad"][doi] = {"label": label, "title": j.get("title"), "date": j.get("publicationDate"),
                             "license": j.get("license"), "size_gb": gb(j.get("storageSize")),
                             "version": j.get("versionNumber")}
        time.sleep(0.3)
    for ds in HF:
        r = get(f"https://huggingface.co/api/datasets/{ds}", params={"full": "true"})
        s = get("https://datasets-server.huggingface.co/size", params={"dataset": ds})
        j = r.json() if r else {}
        card = j.get("cardData") or {}
        sib = [x.get("rfilename") for x in j.get("siblings", [])]
        res["hf"][ds] = {"license": card.get("license"), "modified": j.get("lastModified"), "gated": j.get("gated"),
                         "n_files": len(sib), "files_sample": sib[:12],
                         "size_gb": gb(((s.json() if s else {}).get("size", {}).get("dataset", {}) or {}).get("num_bytes_original_files"))}
    for rid in CALTECH:
        r = get(f"https://data.caltech.edu/api/records/{rid}")
        if r:
            j = r.json()
            files = (j.get("files") or {}).get("entries") or {}
            res["caltech"][rid] = {"title": j.get("metadata", {}).get("title"),
                                   "date": j.get("metadata", {}).get("publication_date"),
                                   "license": [x.get("id") for x in j.get("metadata", {}).get("rights", [])],
                                   "files": [(k, gb(v.get("size"))) for k, v in list(files.items())[:15]]}
        else:
            res["caltech"][rid] = {"error": "not reachable"}
    for repo in GITHUB:
        r = get(f"https://api.github.com/repos/{repo}")
        if not r:
            res["github"][repo] = {"error": "not found or rate-limited"}
            continue
        j = r.json()
        res["github"][repo] = {"stars": j.get("stargazers_count"), "pushed": (j.get("pushed_at") or "")[:10],
                               "license": (j.get("license") or {}).get("spdx_id"), "archived": j.get("archived"),
                               "lang": j.get("language"), "desc": (j.get("description") or "")[:110]}
        time.sleep(0.5)
    (OUT / "datasets_meta.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in res.items():
        print(f"== {k}")
        for name, m in v.items():
            print(name, json.dumps(m, ensure_ascii=False)[:420])


if __name__ == "__main__":
    main()

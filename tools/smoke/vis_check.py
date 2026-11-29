"""Smoke test for the Windows `vis` env (FlyVis).
Builds the connectome-constrained visual network from the package's built-in connectome.
Pretrained ensemble is checked if present
(download separately with `flyvis download-pretrained`).
Run: envs/vis/Scripts/python.exe tools/smoke/vis_check.py
"""
import time

import torch
import flyvis
from flyvis.network import Network

print("flyvis", getattr(flyvis, "__version__", "?"), "root", flyvis.root_dir)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
t0 = time.perf_counter()
net = Network()
print(f"Network built in {time.perf_counter() - t0:.1f} s; cell types {len(net.connectome.unique_cell_types)}; "
      f"nodes {net.n_nodes:,}; edges {net.n_edges:,}")
results = flyvis.results_dir
ens = list(results.glob("flow/0000/*")) if results.exists() else []
print(f"pretrained models found: {len(ens)} in {results}")
print("VIS_OK")

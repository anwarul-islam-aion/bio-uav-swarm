"""Smoke test for the Windows `core` env.

1. torch sees the GPU and a sparse CSR matrix-vector product runs on it (the LIF engine's core op).
2. pyarrow/pandas read the FlyWire v783 edge table that ships with the Shiu repo,
   and the neuron/edge counts are printed (first look at the data, no analysis).
Run: envs/core/Scripts/python.exe tools/smoke/core_check.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import scipy
import torch

ROOT = Path(__file__).resolve().parents[2]
print(f"torch {torch.__version__}  cuda build {torch.version.cuda}  available {torch.cuda.is_available()}")
print(f"numpy {np.__version__}  scipy {scipy.__version__}  pandas {pd.__version__}  pyarrow {pyarrow.__version__}")

dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda":
    p = torch.cuda.get_device_properties(0)
    print(f"GPU {p.name}  {p.total_memory / 2**30:.1f} GiB  sm_{p.major}{p.minor}")

# Sparse CSR SpMV at roughly whole-brain scale: 140k nodes, 15M random edges, batch of 8.
n, nnz, batch = 140_000, 15_000_000, 8
g = torch.Generator().manual_seed(0)
rows = torch.randint(0, n, (nnz,), generator=g)
cols = torch.randint(0, n, (nnz,), generator=g)
vals = torch.randn(nnz, generator=g)
A = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n, n)).coalesce().to_sparse_csr().to(dev)
x = torch.randn(n, batch, device=dev)
y = A @ x
if dev == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
reps = 50
for _ in range(reps):
    y = A @ x
if dev == "cuda":
    torch.cuda.synchronize()
dt = (time.perf_counter() - t0) / reps
mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else float("nan")
print(f"SpMM n={n} nnz={A.values().numel()} batch={batch}: {dt * 1e3:.2f} ms/step on {dev}, peak {mem:.2f} GiB")

f = ROOT / "repos" / "Drosophila_brain_model" / "Connectivity_783.parquet"
df = pd.read_parquet(f)
print(f"{f.name}: {len(df):,} rows, columns {list(df.columns)}")
pre, post = df.columns[0], df.columns[1]
print(f"unique pre {df[pre].nunique():,}  unique post {df[post].nunique():,}")
print("CORE_OK")

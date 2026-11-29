# Setup

## Hardware

Everything was developed on a laptop: Intel i7-11800H, 16 GB RAM, NVIDIA RTX 3050 Ti (4 GB),
Windows 11 with WSL2 (Ubuntu 22.04). Any CUDA GPU with 4 GB or more runs one fleet of five brains.
The planar simulator also runs on the CPU, slowly.

## Python environments

| Env | Where | Python | Main packages | Used for |
|---|---|---|---|---|
| `core` | Windows or Linux | 3.12 | PyTorch (CUDA), NumPy, SciPy, pandas, pyarrow, Matplotlib; optional Triton | connectome loading, spiking engine, planar simulators, controller server, figures |
| `brian` | Linux / WSL | 3.12 | Brian2 + Cython | reference runs for the engine check |
| ROS 2 system Python | Ubuntu 22.04 | 3.10 | ROS 2 Humble, Gazebo Harmonic bindings | Gazebo bridge (`sim3d/g_bridge.py`) |

Quick install of `core`:

```bash
python -m venv envs/core
source envs/core/bin/activate            # Windows: envs\core\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # pick your CUDA build
pip install -r requirements.txt
```

The scripts `tools/setup_envs_windows.sh` and `tools/setup_envs_wsl.sh` build the same environments
with [uv](https://github.com/astral-sh/uv). With Triton installed (`triton` on Linux,
`triton-windows` on Windows), `src/netsim/lif_fast.py` fuses the per-neuron update with
`torch.compile`; without it the engine falls back to eager PyTorch.

Smoke checks: `tools/smoke/*_check.py`, each prints `<NAME>_OK`.

## Data

| Dataset | Get it | Size | Used for |
|---|---|---|---|
| Male CNS connectome v1.0 (FlyEM, Janelia) | `bash tools/fetch_malecns.sh` → `data/male_cns/v1.0/` | about 2.4 GB | the network |
| FlyWire v783, as packaged with the Shiu *et al.* whole-brain model | clone `philshiu/Drosophila_brain_model` into `repos/` | about 0.1 GB | engine check against Brian2 |
| MABe22 fly groups (Caltech Data) | data.caltech.edu, record 8kdn3-95j37 | 4–10 GB | fly spacing statistics |
| FlyMABe2022 v3, test1 split (Hugging Face) | `kristinbranson/FlyMABe2022` | 10.6 GB | fly spacing rule fit and held-out test |

`tools/check_datasets.py` checks the public records. Fly-tracking files are pickled object arrays:
load them only with `src/flydata/safe_npy.py`, which uses an allow-listed unpickler, never with
`np.load(allow_pickle=True)`.

Datasets keep their own licences; none is redistributed in this repository.

## Engine timings (RTX 3050 Ti)

| Run | Result |
|---|---|
| Brian2, whole-brain reference benchmark, 30 × 1 s | 376 s on 2 processes |
| `netsim.lif` (reference PyTorch engine), same benchmark in one batch | 77 s, r = 0.9994 vs Brian2 |
| `netsim.lif_fast` (fused + CUDA graphs), same benchmark | 34 s, r = 0.9994 vs Brian2 |
| `lif_fast`, male CNS 25.6 M edges | 1 brain: 0.54 ms per 0.1 ms step · 8: 0.94 ms · 32: 3.5 ms |

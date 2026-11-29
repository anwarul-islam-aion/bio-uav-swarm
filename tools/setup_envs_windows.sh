#!/usr/bin/env bash
# Builds the Windows envs `core` and `vis` with uv. Run in Git Bash from anywhere:
#   bash "/path/to/CONFLY/tools/setup_envs_windows.sh" [core|vis|all]
# Re-running is safe: uv only installs what is missing. Lock files go to envs/<name>.lock.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv"   # same drive as envs/ -> hardlinks, torch stored once
export UV_LINK_MODE=hardlink
# managed Python on F: (installing into %APPDATA%\uv\python failed on this laptop)
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
# call uv.exe directly: `python -m uv` makes uv reuse the Store Python that launched it
UVBIN=$(python -c "import uv; print(uv.find_uv_bin())")
uv_() { "$UVBIN" "$@"; }
UV=uv_
PY=3.12
what=${1:-all}
$UV python install "$PY"

# only-managed: the Microsoft Store Python cannot be copied into a venv (os error 6000)
mkenv() { [ -x "envs/$1/Scripts/python.exe" ] || $UV venv --python "$PY" --python-preference only-managed "envs/$1"; }
lock()  { $UV pip freeze --python "envs/$1/Scripts/python.exe" > "envs/$1.lock.txt"; }

if [ "$what" = core ] || [ "$what" = all ]; then
  # graph pipeline + PyTorch sparse LIF engine (+ numba for adfly-connectome scripts)
  mkenv core
  $UV pip install --python envs/core/Scripts/python.exe --torch-backend=auto \
    torch numpy scipy pandas pyarrow numba matplotlib networkx pyyaml tqdm pytest ipykernel
  lock core
fi

if [ "$what" = vis ] || [ "$what" = all ]; then
  # FlyVis (editable, pinned clone in repos/flyvis; pretrained models go to repos/flyvis/data)
  mkenv vis
  $UV pip install --python envs/vis/Scripts/python.exe --torch-backend=auto -e repos/flyvis
  lock vis
fi
echo "windows envs done: $what"

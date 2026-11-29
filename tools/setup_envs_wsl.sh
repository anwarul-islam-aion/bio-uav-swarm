#!/usr/bin/env bash
# Builds the WSL (Ubuntu-22.04) envs `brian`, `body`, `sim` with uv. Run from Windows:
#   wsl -d Ubuntu-22.04 -- bash "/path/to/CONFLY/tools/setup_envs_wsl.sh" [brian|body|sim|all]
# Envs live on the WSL disk (~/confly/envs, fast I/O); lock files are copied back to F:.
# Packages are pinned to the commits in sources.csv. Re-running is safe.
set -euo pipefail
UV=~/.local/bin/uv
E=~/confly/envs
LOCKS="$(cd "$(dirname "$0")/.." && pwd)/envs"
mkdir -p "$E" "$LOCKS"
what=${1:-all}

mkenv() { [ -x "$E/$1/bin/python" ] || $UV venv --python "$2" "$E/$1"; }
lock()  { $UV pip freeze --python "$E/$1/bin/python" > "$LOCKS/wsl-$1.lock.txt"; }

if [ "$what" = brian ] || [ "$what" = all ]; then
  # Brian2 reference (Shiu 2024 model; adfly-connectome reruns used brian2 2.10.1). gcc 11 is on the system.
  mkenv brian 3.12
  $UV pip install --python "$E/brian/bin/python" brian2==2.10.1 cython sympy \
    numpy pandas pyarrow scipy joblib numba matplotlib ipykernel
  lock brian
fi

if [ "$what" = body ] || [ "$what" = all ]; then
  # FlyBody (pins numpy 1.26.4; tested on 3.10). Base install only: no TensorFlow/acme RL stack yet.
  mkenv body 3.10
  $UV pip install --python "$E/body/bin/python" \
    "flybody @ git+https://github.com/TuragaLab/flybody@d015e9bfe441bd90ae431bac24c55cb74bdbce26"
  lock body
fi

if [ "$what" = sim ] || [ "$what" = all ]; then
  # Crazyflow (JAX on GPU) + gym-pybullet-drones. torch is CPU-only here so its CUDA libs
  # cannot clash with JAX's; SB3 PPO on pybullet is CPU-bound anyway.
  mkenv sim 3.12
  $UV pip install --python "$E/sim/bin/python" --torch-backend=cpu \
    "crazyflow[gpu] @ git+https://github.com/learnsyslab/crazyflow@d1291b0c94bad360f35ac775e069ff5e39db9b85" \
    "gym-pybullet-drones @ git+https://github.com/utiasDSL/gym-pybullet-drones@410c2395947fb850cfcdf7a2b7f17be0eac44a7e"
  lock sim
fi
echo "wsl envs done: $what"

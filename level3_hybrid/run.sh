#!/usr/bin/env bash
set -euo pipefail
folder="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$folder/.."
source "$folder/profile.sh"
export SCIPY_ARRAY_API=1 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
exec pixi run python scripts/sim.py --config "$folder/level3_attitude.toml" --controller "$folder/controller.py" "$@"

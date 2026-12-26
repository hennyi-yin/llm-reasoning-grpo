#!/usr/bin/env bash
# Round 38 on a host with one BF16 NVIDIA GPU, from the repository root.
# Needs the round 35 and 37 files first: unpack recipe-after-inputs.tar.gz here.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
venv="${VENV:-$HOME/.venvs/llm-reasoning-grpo}"
export PYTHONUNBUFFERED=1
nvidia-smi
[[ -x "$venv/bin/python" ]] || uv venv --clear --python 3.12 "$venv"
# Not skipped on restart: an interrupted install must be completed. Quick when nothing is missing.
uv pip sync --python "$venv/bin/python" requirements-lock.txt
# shellcheck disable=SC1091
source "$venv/bin/activate"
source scripts/runtime_env.sh
python -m scripts.run_recipe_after
mapfile -t best < <(python -c '
import glob, json
for path in sorted(glob.glob("results/recipe_after/selected_*.json")):
    print(json.load(open(path))["checkpoint"])')
tar -czf recipe-after-evidence.tar.gz --exclude='optimizer.pt' \
  results/recipe_after results/followup/work/recipe_after "${best[@]}"
sha256sum recipe-after-evidence.tar.gz

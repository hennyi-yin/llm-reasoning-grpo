#!/usr/bin/env bash
# Round 41 on a host with one BF16 NVIDIA GPU, from the repository root.
# Needs round 35 data and round 39 answers first: unpack recipe-repeat-inputs.tar.gz here.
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
python -m scripts.run_recipe_repeat
bash scripts/recipe_repeat_pack.sh

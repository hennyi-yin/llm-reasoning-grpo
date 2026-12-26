#!/usr/bin/env bash
# Round 36 on a host with one BF16 NVIDIA GPU, from the repository root.
# Needs round 35's files first: unpack recipe-controls-inputs.tar.gz here.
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
adapter=checkpoints/grpo_no_sft/checkpoint-400
if [[ ! -f "$adapter/adapter_model.safetensors" ]]; then
  rm -rf "$adapter.part"; mkdir -p "$adapter.part" release_assets
  curl -fL --retry 3 -o release_assets/ablation-adapter.tar.gz \
    https://github.com/hennyi-yin/llm-reasoning-grpo/releases/download/v1.0.0/ablation-adapter.tar.gz
  tar -xzf release_assets/ablation-adapter.tar.gz -C "$adapter.part"
  rm -rf "$adapter"; mv "$adapter.part" "$adapter"
fi
python -m scripts.run_recipe_controls
best="$(python -c 'import json; print(json.load(open("results/recipe_controls/selected_grpo.json"))["checkpoint"])')"
tar -czf recipe-controls-evidence.tar.gz --exclude='optimizer.pt' \
  results/recipe_controls results/followup/work/recipe_controls "$best"
sha256sum recipe-controls-evidence.tar.gz

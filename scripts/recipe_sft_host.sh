#!/usr/bin/env bash
# Round 35 on a Linux or WSL host with one BF16 NVIDIA GPU, from the repository root.
# Creates no cloud resources and stops none: shut a rented machine down yourself.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode="${1:-all}"
venv="${VENV:-$HOME/.venvs/llm-reasoning-grpo}"
export PYTHONUNBUFFERED=1
nvidia-smi
[[ -x "$venv/bin/python" ]] || uv venv --clear --python 3.12 "$venv"
# Not skipped on restart: an interrupted install must be completed. Quick when nothing is missing.
uv pip sync --python "$venv/bin/python" requirements-lock.txt
# shellcheck disable=SC1091
source "$venv/bin/activate"
source scripts/runtime_env.sh
adapter=checkpoints/sft/checkpoint-436
if [[ ! -f "$adapter/adapter_model.safetensors" ]]; then
  rm -rf "$adapter.part"; mkdir -p "$adapter.part" release_assets
  curl -fL --retry 3 -o release_assets/sft-adapter.tar.gz \
    https://github.com/hennyi-yin/llm-reasoning-grpo/releases/download/v1.0.0/sft-adapter.tar.gz
  tar -xzf release_assets/sft-adapter.tar.gz -C "$adapter.part"
  rm -rf "$adapter"; mv "$adapter.part" "$adapter"
fi
python -m scripts.run_recipe_sft "$mode"
tar -czf recipe-sft-evidence.tar.gz --exclude='optimizer.pt' --exclude='adapters/scale-*' \
  results/recipe_sft results/followup/work/recipe_sft
sha256sum recipe-sft-evidence.tar.gz

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source scripts/runtime_env.sh
python -m src.protocol verify
python train_opening.py --resume checkpoints/sft/checkpoint-436
python -m src.select_checkpoint --config configs/sft.yaml --reuse
python -m src.merge --config configs/sft.yaml --output checkpoints/sft_merged
python -m src.train_grpo --config configs/grpo.yaml
python -m src.select_checkpoint --config configs/grpo.yaml --reuse
python -m src.merge --config configs/grpo.yaml --output models/goal
python compare.py controls
for arm in goal old direct; do python compare.py "$arm"; done
python compare.py score

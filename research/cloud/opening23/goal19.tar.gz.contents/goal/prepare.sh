#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e experiment
git clone --no-checkout --no-local ../repo experiment
cd experiment
test "$(git rev-parse HEAD)" = aad67403dd34bfbb892f15fac7f03495c880af88
git read-tree HEAD
git restore --worktree --source=HEAD -- src configs tests docs/frozen_manifest.json splits scripts/runtime_env.sh requirements-lock.txt results/selected_grpo.json results/selected_ablation.json results/selected_sft.json results/final_eval/grpo--gsm8k/manifest.json
mkdir references
mv results/selected_*.json references/
mv results/final_eval/grpo--gsm8k/manifest.json references/gsm8k.json
cp ../target.py src/goal_target.py
cp ../{compare.py,train_goal.py,audit.json,run.sh} .
python -m src.protocol verify
bash ../sparse.sh

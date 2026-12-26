#!/usr/bin/env bash
# Collect round 40's results into one archive. Safe to run at any time, also before the end.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
tar -czf recipe-olmo-evidence.tar.gz --exclude='optimizer.pt' --exclude='*.tmp' --warning=no-file-changed \
  results/recipe_olmo results/followup/work/recipe_olmo \
  $(ls -d checkpoints/recipe_olmo/grpo-*/checkpoint-300 2>/dev/null || true) || [[ $? == 1 ]]
sha256sum recipe-olmo-evidence.tar.gz

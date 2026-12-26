#!/usr/bin/env bash
# Collect round 41's results into one archive. Safe to run at any time, also before the end.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
tar -czf recipe-repeat-evidence.tar.gz --exclude='optimizer.pt' --exclude='*.tmp' --warning=no-file-changed \
  results/recipe_repeat results/followup/work/recipe_repeat \
  $(ls -d checkpoints/recipe_repeat/grpo-*/checkpoint-300 2>/dev/null || true) || [[ $? == 1 ]]
sha256sum recipe-repeat-evidence.tar.gz

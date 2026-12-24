#!/usr/bin/env bash
# Collect round 42's results into one archive. Safe to run at any time, also before the end.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
tar -czf recipe-length-evidence.tar.gz --exclude='optimizer.pt' --exclude='*.tmp' --warning=no-file-changed \
  results/recipe_length results/followup/work/recipe_length || [[ $? == 1 ]]
sha256sum recipe-length-evidence.tar.gz

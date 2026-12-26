#!/usr/bin/env bash
# Collect round 45's results into one archive. Safe to run at any time, also before the end.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
tar -czf recipe-shorten-evidence.tar.gz --exclude='optimizer.pt' --exclude='*.tmp' --warning=no-file-changed \
  results/recipe_shorten results/followup/work/recipe_shorten || [[ $? == 1 ]]
sha256sum recipe-shorten-evidence.tar.gz

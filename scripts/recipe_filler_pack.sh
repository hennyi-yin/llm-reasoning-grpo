#!/usr/bin/env bash
# Collect round 43's results into one archive. Safe to run at any time, also before the end.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
tar -czf recipe-filler-evidence.tar.gz --exclude='optimizer.pt' --exclude='*.tmp' --warning=no-file-changed \
  results/recipe_filler results/followup/work/recipe_filler || [[ $? == 1 ]]
sha256sum recipe-filler-evidence.tar.gz

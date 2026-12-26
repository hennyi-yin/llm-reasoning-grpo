#!/usr/bin/env bash
# Collect round 44's results into one archive. Safe to run at any time, also before the end.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mapfile -t best < <(python3 -c '
import glob, json
for path in sorted(glob.glob("results/recipe_mix/selected_*.json")):
    print(json.load(open(path))["checkpoint"])')
tar -czf recipe-mix-evidence.tar.gz --exclude='optimizer.pt' --exclude='*.tmp' --warning=no-file-changed \
  results/recipe_mix results/followup/work/recipe_mix "${best[@]}" || [[ $? == 1 ]]
sha256sum recipe-mix-evidence.tar.gz

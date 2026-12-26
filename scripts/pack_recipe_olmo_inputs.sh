#!/usr/bin/env bash
# Pack what round 40 needs: round 35's training data. Usage: bash <this> ROUND35_ROOT
set -euo pipefail
out="$PWD/recipe-olmo-inputs.tar.gz"
tar -czf "$out" -C "$(realpath "${1:?directory holding the unpacked round 35 results}")" \
  results/recipe_sft/data.json results/followup/work/recipe_sft/train.json
sha256sum "$out"

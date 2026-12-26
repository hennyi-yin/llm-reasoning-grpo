#!/usr/bin/env bash
# Pack what round 41 needs: round 35's training data and round 39's final answers.
# Usage: bash <this> ROUND35_ROOT ROUND39_ROOT
set -euo pipefail
out="$PWD/recipe-repeat-inputs.tar.gz"
r35="$(realpath "${1:?directory holding the unpacked round 35 results}")"
r39="$(realpath "${2:?directory holding the unpacked round 39 results}")"
[[ -f "$r39/results/recipe_base/summary.json" ]] || { echo "Round 39 is not finished" >&2; exit 1; }
tar -czf "$out" \
  -C "$r35" results/recipe_sft/data.json results/followup/work/recipe_sft/train.json \
  -C "$r39" results/followup/work/recipe_base/final
sha256sum "$out"

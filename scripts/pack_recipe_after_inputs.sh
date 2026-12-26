#!/usr/bin/env bash
# Pack what round 38 needs: round 35 training data, the token surprise scores, and round
# 37's final answers. Usage: bash <this> ROUND35_ROOT SURPRISE_ROOT ROUND37_ROOT
set -euo pipefail
out="$PWD/recipe-after-inputs.tar.gz"
r35="$(realpath "${1:?directory holding the unpacked round 35 results}")"
surprise="$(realpath "${2:?directory where src.token_surprise was run}")"
r37="$(realpath "${3:?directory holding the unpacked round 37 results}")"
final=results/followup/work/recipe_seeds/final
[[ -f "$r37/results/recipe_seeds/summary.json" ]] || { echo "Round 37 is not finished" >&2; exit 1; }
tar -czf "$out" \
  -C "$r35" results/recipe_sft/data.json results/followup/work/recipe_sft/train.json \
  -C "$surprise" results/followup/work/token_surprise/human.json results/token_surprise/summary.json \
  -C "$r37" "$final"
sha256sum "$out"

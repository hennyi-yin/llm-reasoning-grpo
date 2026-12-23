#!/usr/bin/env bash
# Pack the round 35 training data and round 36 final answers that round 37 needs.
# Usage: bash <this> ROUND35_ROOT ROUND36_ROOT
set -euo pipefail
out="$PWD/recipe-seeds-inputs.tar.gz"
r35="$(realpath "${1:?directory holding the unpacked round 35 results}")"
r36="$(realpath "${2:?directory holding the unpacked round 36 results}")"
final=results/followup/work/recipe_controls/final
tar -czf "$out" \
  -C "$r35" results/recipe_sft/data.json results/followup/work/recipe_sft/train.json \
  -C "$r36" "$final/C.json" "$final/C-GRPO.json" "$final/direct.json"
sha256sum "$out"

#!/usr/bin/env bash
# Pack what round 37 needs: round 35 training data, saved round 35 and 36 answers, and the
# token surprise scores. Usage: bash <this> ROUND35_ROOT ROUND36_ROOT SURPRISE_ROOT
set -euo pipefail
out="$PWD/recipe-seeds-inputs.tar.gz"
r35="$(realpath "${1:?directory holding the unpacked round 35 results}")"
r36="$(realpath "${2:?directory holding the unpacked round 36 results}")"
surprise="$(realpath "${3:?directory where src.token_surprise was run}")"
a="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["A"])' \
  "$r35/results/recipe_sft/comparison.json")"
final=results/followup/work/recipe_controls/final
tar -czf "$out" \
  -C "$r35" results/recipe_sft/data.json results/recipe_sft/comparison.json \
  results/followup/work/recipe_sft/train.json "results/followup/work/recipe_sft/dev/$a.json" \
  -C "$r36" "$final/C.json" "$final/C-GRPO.json" "$final/direct.json" \
  results/followup/work/recipe_controls/dev/base.json \
  -C "$surprise" results/followup/work/token_surprise/human.json results/token_surprise/summary.json
sha256sum "$out"

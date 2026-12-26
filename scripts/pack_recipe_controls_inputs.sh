#!/usr/bin/env bash
# Pack the round 35 files that round 36 starts from. Usage: bash <this> ROUND35_ROOT
set -euo pipefail
out="$PWD/recipe-controls-inputs.tar.gz"
cd "${1:?directory holding the unpacked round 35 results}"
work=results/followup/work/recipe_sft
read -r a c < <(python3 -c '
import json
s = json.load(open("results/recipe_sft/comparison.json"))["selected"]
print(s["A"], s["C"])')
# Epoch 1 or 2 is the first or second saved checkpoint, in step order.
adapter="$(printf '%s\n' "$work"/adapters/C/checkpoint-* | sort -V | sed -n "${c#C-}p")"
# Keep both C folders so the epoch still maps to the right one after unpacking.
tar -czf "$out" --exclude=optimizer.pt \
  results/recipe_sft/{data,comparison}.json "$work/train.json" "$work/train_C.json" \
  "$work/dev/$a.json" "$work"/adapters/C/checkpoint-*
echo "selected adapter: $adapter"
sha256sum "$out"

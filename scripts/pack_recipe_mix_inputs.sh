#!/usr/bin/env bash
# Pack what round 44 needs: round 35's training data, round 42's arm S, the untrained
# model's final answers, and the final answers of rounds 37 and 38.
# Usage: bash <this> ROUND35_ROOT ROUND37_ROOT ROUND38_ROOT ROUND42_ROOT
set -euo pipefail
out="$PWD/recipe-mix-inputs.tar.gz"
r35="$(realpath "${1:?directory holding the unpacked round 35 results}")"
r37="$(realpath "${2:?directory holding the unpacked round 37 results}")"
r38="$(realpath "${3:?directory holding the unpacked round 38 results}")"
r42="$(realpath "${4:?directory holding the unpacked round 42 results}")"
work=results/followup/work
for s in 43 44; do
  [[ -d "$r42/$work/recipe_length/adapters/S-$s" ]] || { echo "No adapter S-$s" >&2; exit 1; }
done
tar -czf "$out" --exclude='optimizer.pt' \
  -C "$r35" results/recipe_sft/data.json $work/recipe_sft/train.json \
  -C "$r37" $work/recipe_seeds/final/{direct,staged}-{43,44}.json \
  -C "$r38" $work/recipe_after/final/{sft,grpo}_A-{43,44}.json \
  -C "$r42" $work/recipe_length/adapters/S-{43,44} $work/recipe_length/final/{base,S-43,S-44}.json \
  $work/recipe_length/dev/S-{43,44}-{1,2}.json $work/recipe_length/train_S-{43,44}.json
sha256sum "$out"

#!/usr/bin/env bash
# Build and pack round 45's training data. Needs the tokenizer and GSM8K's train split, but no GPU.
# Usage: bash <this> ROUND35_ROOT
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
r35="$(realpath "${1:?directory holding the unpacked round 35 results}")"
rm -f results/recipe_shorten/data.json results/followup/work/recipe_shorten/train.json  # an earlier build
python -m src.recipe_shorten build --round35 "$r35"
tar -czf recipe-shorten-inputs.tar.gz results/recipe_shorten/data.json results/followup/work/recipe_shorten/train.json
sha256sum recipe-shorten-inputs.tar.gz

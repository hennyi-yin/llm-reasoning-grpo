#!/usr/bin/env bash
# Build and pack round 42's training data. Needs the tokenizer but no GPU.
# Usage: bash <this> ROUND35_ROOT ROUND36_ROOT
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
r35="$(realpath "${1:?directory holding the unpacked round 35 results}")"
r36="$(realpath "${2:?directory holding the unpacked round 36 results}")"
python -m src.recipe_length build --round35 "$r35" --round36 "$r36"
tar -czf recipe-length-inputs.tar.gz results/recipe_length/data.json results/followup/work/recipe_length/train.json
sha256sum recipe-length-inputs.tar.gz

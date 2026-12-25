#!/usr/bin/env bash
# Build and pack round 43's training data. Needs the tokenizer but no GPU.
# Usage: bash <this> ROUND35_ROOT ROUND36_ROOT ROUND42_ROOT
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
r35="$(realpath "${1:?directory holding the unpacked round 35 results}")"
r36="$(realpath "${2:?directory holding the unpacked round 36 results}")"
r42="$(realpath "${3:?directory holding the unpacked round 42 results}")"
python -m src.recipe_filler build --round35 "$r35" --round36 "$r36" --round42 "$r42"
tar -czf recipe-filler-inputs.tar.gz results/recipe_filler/data.json results/followup/work/recipe_filler/train.json
sha256sum recipe-filler-inputs.tar.gz

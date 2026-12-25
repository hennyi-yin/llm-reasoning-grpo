#!/usr/bin/env bash
# Build and pack round 43's training data. Run `python -m src.recipe_expand sample --round42 ...`
# on a GPU first; this step needs only the tokenizer.
# Usage: bash <this> ROUND35_ROOT ROUND36_ROOT ROUND42_ROOT
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
r35="$(realpath "${1:?directory holding the unpacked round 35 results}")"
r36="$(realpath "${2:?directory holding the unpacked round 36 results}")"
r42="$(realpath "${3:?directory holding the unpacked round 42 results}")"
python -m src.recipe_expand build --round35 "$r35" --round36 "$r36" --round42 "$r42"
tar -czf recipe-expand-inputs.tar.gz results/recipe_expand/data.json results/followup/work/recipe_expand/train.json
sha256sum recipe-expand-inputs.tar.gz

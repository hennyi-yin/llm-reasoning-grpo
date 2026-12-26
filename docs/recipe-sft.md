# Round 35: solution source and learning rate in GSM8K SFT

**Status: frozen design, not yet run.** SFT costs this model accuracy before GRPO
starts: base scores 910/1,319 on GSM8K and SFT 787/1,319 (977 and 787 when clear
unboxed answers count). This experiment changes two parts of the SFT recipe,
one at a time and together, and measures the dev loss.

| | Learning rate 1e-4 | Learning rate 5e-6 |
|---|---|---|
| Human solutions | A, the original recipe | B |
| The base model's own solutions | C | D |

## Stage 0: inference and data

- Evaluate base and the released SFT-436 adapter at 25, 50, 75 and 100% strength on
  the 500 dev questions. Scaling edits `lora_alpha` only.
- Sample eight base solutions (temperature 0.7) for each of the 6,973 training
  questions. The prompt never contains the reference.
- Keep one randomly chosen solution that ends normally, has the right final answer
  and fits in 1,024 tokens. Its text is kept, its boxes are unwrapped, and it is
  closed with the same `The final answer is \boxed{...}.` line as the human targets.
- Drop questions with no usable solution from **every** arm. `data.json` records how
  many were dropped. The dropped questions are probably harder than average.
- `audit_sample.json` holds 50 random kept solutions for a manual check of the
  reasoning. A right answer does not prove right reasoning. The check informs the
  interpretation and does not block training.

## Stage 1: four SFT runs

All arms use the same questions in the same order, two epochs, the rank-16 LoRA and
all other settings of `configs/sft.yaml`, and seed 42. Each arm keeps the epoch with
more strict-correct dev answers, with ties going to the earlier one.

Dev answers come from the frozen evaluator (greedy, 1,024 tokens). Two scores:

- **Strict:** the original last-box rule.
- **Clear:** also accepts an explicit unboxed final answer, or a finished answer with
  no box whose last line has one number and no equals sign. On the saved GSM8K test
  answers this gives base 969, against 977 after manual review, and leaves the three
  trained models unchanged at 787, 843 and 981.

**Gate for GRPO.** An arm advances if it recovers at least half of arm A's
clear-score loss against base and beats arm A on the strict score. At most two arms
advance. If arm A shows no loss against base, no arm advances. The report also gives
the recovered fraction if every unresolved base answer were correct.

Test data is not read. Self-generated targets are longer, so C and D also train on
more tokens. A win for C or D needs a length-matched control before it is credited to
the solution source. One seed per arm does not measure training variation.

## Run

On a Linux or WSL host with `uv` and one BF16 NVIDIA GPU with at least 12 GB. Ubuntu
packages needed: `build-essential`, `python3-dev`, `pkg-config`.

```bash
bash scripts/recipe_sft_host.sh stage0   # scaling and self-generation only
bash scripts/recipe_sft_host.sh all      # everything; skips finished stages
cat results/followup/work/recipe_sft/status.json
```

The script restores the released adapter, checks its hash, resumes from the last
finished stage or epoch, and packs the results into `recipe-sft-evidence.tar.gz`. It
does not create or delete cloud resources.

On Google Cloud, `scripts/gcp_recipe_sft.sh` creates one Spot VM that runs `all`,
powers itself off, and stops after 480 billed minutes in total. The stopped VM's disk
keeps the results, and still costs storage, until `fetch` and `delete`. The VM has no
public IP; a temporary Cloud Router and NAT give it internet access, and `delete`
removes them as well.

To score remaining unclear answers by hand, read `review_queue.json` in the work
directory, which hides the model and the reference. Write
`results/recipe_sft/manual_answers.json` as a map from text hash to answer or `null`,
then rerun `python -m src.recipe_sft report`.

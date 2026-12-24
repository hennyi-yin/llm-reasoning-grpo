# Round 41: does round 39's result hold with new training seeds?

**Status: rules written before the run.**

[Round 39](recipe-base.md) trained each route once from Qwen2.5-1.5B without instruction
tuning. One run cannot show how much of a difference comes from the seed, and in this
project a lead from one seed has already shrunk when two more were added.
[Henderson et al.](https://arxiv.org/abs/1709.06560) show the same for reinforcement
learning in general. This round repeats round 39 with seeds 43 and 44.

The seed sets data order, LoRA initialisation, dropout and GRPO sampling. Data, prompt, end
token, learning rates, 300 GRPO steps, GPU type, software versions and the 1,201 GSM1k
questions stay the same. GRPO models are scored at step 300.

| Route | Before GRPO |
|---|---|
| direct | nothing |
| H | SFT on the 6,744 human solutions |
| F | SFT on eight sums with a boxed answer |

## Predictions

Both use the strict (boxed) score, averaged over the two new seeds, with a 95% interval from
resampling questions. Seed 42 is shown beside them and never pooled, because its result
was known when this was written.

- **P1.** H then GRPO is worse than GRPO alone: interval below zero and both seeds negative.
- **P2.** F then GRPO is no worse than H then GRPO by the 3-point margin: interval above −3.

If P1 fails, round 39's main result is reported as not repeated, whatever the average over
all three seeds is.

## Limits

- Three seeds in total show whether the sign is stable. They do not give a reliable interval
  over seeds, so the spread is listed and not turned into one.
- Same model, data and GRPO length as round 39, so nothing here widens its scope.
- If the run stops early, `through_43.json` is descriptive only.

## Run

```bash
bash scripts/pack_recipe_repeat_inputs.sh ROUND35_ROOT ROUND39_ROOT
ROUND=41 PROJECT=... IMAGE_FAMILY=... BUDGET_MINUTES=... bash scripts/gcp_recipe_sft.sh create
ROUND=41 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

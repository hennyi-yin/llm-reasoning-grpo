# Round 37: new seeds for the main comparison, and a test of surprising tokens

**Status: frozen design, not yet run.** In [round 36](recipe-controls.md), SFT on the
model's own solutions followed by GRPO matched direct GRPO on GSM1k, but each route was
trained once. It is also still open why human solutions hurt.

## Part 1: surprising tokens

This part runs if predictions 1 and 2 of the [surprising-token check](token-surprise.md)
hold. The first version of this page required all three. That was changed after the
check. Too few human and own solutions have similar lengths to test prediction 3, and the
stand-in comparison with brief own solutions was weaker than hoped. Both arms here
train on identical text, so this test separates surprise from length directly. They repeat round 35's arm A: human solutions, learning rate 1e-4,
two epochs, seed 42.

| Arm | Reply tokens left out of the loss |
|---|---|
| M | Those the base model finds surprising (above 2.5 nats) |
| R | The same number per solution, drawn at random from the other tokens |

The model still reads every token, and both arms learn from equally many. Each keeps
the epoch with more strict-correct dev answers, ties to the earlier.

**Supported** if M regains at least half of arm A's clear-score loss against base, and
M beats R with a 95% interval above zero. If M and R recover equally, the number of
trained tokens explains the gain and the surprise explanation is rejected.

## Part 2: new seeds

For each new seed, both routes are trained from scratch on the same machine:

- **Staged:** SFT on the own solutions (arm C's data and settings), best epoch on dev,
  merge, then 600 GRPO steps and the best of 12 checkpoints on dev.
- **Direct:** the same GRPO from base.

The seed sets data order, LoRA initialisation, dropout and GRPO sampling. The training
questions and the chosen own solutions stay the same, so variation from generating the
solutions is not measured.

**Primary result:** staged minus direct on the 1,201 GSM1k questions, strict score,
averaged over the new seeds, with a 95% interval from resampling questions. Round 36's
seed 42 is shown beside it and never pooled, because its result was already known.

| Outcome | Verdict |
|---|---|
| Interval above 0 and every new seed positive | Better |
| Interval below 0 and every new seed negative | Worse |
| Otherwise, lower end above -3 points | Matches within the margin |
| Anything else | Inconclusive |

The interval covers the choice of questions, not of seeds. With this few seeds, the
spread between them is reported but not turned into an interval. If the run stops
early, `through_SEED.json` is descriptive only.

## Run

```bash
bash scripts/pack_recipe_seeds_inputs.sh ROUND35_ROOT ROUND36_ROOT SURPRISE_ROOT
ROUND=37 PROJECT=... IMAGE_FAMILY=... BUDGET_MINUTES=... bash scripts/gcp_recipe_sft.sh create
ROUND=37 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

Set `REGION` and `ZONES` on every command to use a region other than `us-central1`.

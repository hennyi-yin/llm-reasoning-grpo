# Round 39: does the starting model decide whether SFT before GRPO helps?

**Status: predictions written before the run.**

On Qwen2.5-1.5B-Instruct, SFT on human GSM8K solutions before GRPO gave 63.91% on the
GSM8K test, against 74.37% for GRPO alone. A
[study of OLMo-2-1B](https://arxiv.org/abs/2611.26756) reports the opposite on the same
dataset: 60.71% with human-solution SFT first and 35.00% for GRPO alone. In that study a
few toy sums before GRPO worked as well as the human solutions.

**Explanation to test.** GRPO learns only from answers the scorer can read. A model
without instruction tuning rarely gives one, so any SFT that teaches the format makes
GRPO work, whatever it says about reasoning. An instruction-tuned model already has the
format, so SFT on human solutions brings only its harm.

The two studies also differ in learning rate, prompt, scorer, GRPO length and model
family. This round changes only the starting weights and the GRPO length.

## Design

The start is Qwen2.5-1.5B without instruction tuning, with the tokenizer, chat template
and stop tokens of the Instruct model. Three routes share the GRPO recipe, shortened from
600 to 300 steps to fit the time limit, with seed 42.

| Route | Before GRPO |
|---|---|
| direct | nothing |
| H | SFT on the 6,744 human solutions, exactly as round 35 arm A |
| F | SFT on eight sums with a boxed answer, 30 or 60 steps, the first to box 95% of dev answers |

Every model is scored on the 1,201 GSM1k questions, GRPO models at step 300. No GRPO
checkpoint is picked on dev. The strict (boxed) score decides, because GRPO is rewarded
on it. The clear score, which also accepts unboxed final answers, is reported beside it.

## Predictions

- **P1.** Human SFT raises the starting model's strict score (95% interval above zero).
- **P2.** F then GRPO is no worse than H then GRPO by the 3-point margin (interval above −3).
- **P3.** H then GRPO beats GRPO alone only if GRPO alone boxes under 90% of its answers
  at step 300.

**The explanation fails** if H beats F by more than 3 points after GRPO, or if H beats a
GRPO-alone model that boxes at least 95% of its answers. If the untrained model already
boxes 90%, there was no format gap and the test does not apply.

## Limits

- One seed and one model. This gives a direction, not proof.
- 300 GRPO steps, while the Instruct runs had 600, so scores are compared within this
  round and not across rounds.
- The eight sums are answered in one line, so F also teaches short answers.

## Run

```bash
bash scripts/pack_recipe_base_inputs.sh ROUND35_ROOT
ROUND=39 PROJECT=... IMAGE_FAMILY=... BUDGET_MINUTES=... bash scripts/gcp_recipe_sft.sh create
ROUND=39 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

`scripts/recipe_base_pack.sh` on the machine collects whatever has finished.

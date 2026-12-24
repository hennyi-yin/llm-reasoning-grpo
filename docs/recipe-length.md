# Round 42: who wrote the solutions, or only how short they are?

**Status: rules written before the run.**

[Round 35](recipe-sft.md) found that SFT on human solutions lowers accuracy and SFT on the
model's own does not. The two also differ in length. [Round 36](recipe-controls.md) tried
the model's own short solutions, but they missed the preset length check: 25.3% longer than
the human ones, with a limit of 25%. The [free length checks](length-check.md) need no
training, but asking a model to be brief can hurt it in ways that training on short
solutions does not. This round controls length in the training data.

## Design

The same questions serve every arm. A question is used if one of the model's eight sampled
short solutions is correct and within 10% of the human one's length in tokens.

| Arm | Solutions | Length |
|---|---|---|
| H | human | short |
| S | the model's own short ones | short, within 10% of H for each question |
| O | the model's own usual ones | long |

The SFT recipe is round 35's arm A, with seeds 42, 43 and 44: 1e-4 for two epochs, and the
better epoch on dev. There is no GRPO. Every model and the untouched base model answer the
1,201 GSM1k questions once.

- **S minus H** changes the writer at equal length.
- **O minus S** changes the length with one writer.

## Rules

The clear score decides, averaged over three seeds, with a 95% interval from resampling
questions. The harm is base minus H. If its interval includes 0, there is nothing to explain.

| For the writer (S − H) and for length (O − S) | Reading |
|---|---|
| Interval above 0, all three seeds positive, at least half the harm | Most of the harm |
| The same, but less than half | A smaller part |
| Not the above, and the interval ends below half the harm | At most a smaller part |
| Anything else | Unclear |

S minus H is read as a writer effect only if the median answers of S and H after training
differ by at most 25%.

**Prediction.** The writer explains most of the harm, and length a smaller part. Round 36's
unmatched version points that way, so this is a check of that hint and not a fresh guess.

## Limits

- "Writer" covers everything but length: wording, order of steps, surprising words, and that
  own solutions were selected to be correct. This round does not say which of them matters.
- Questions with a matched short solution may be easier than the rest. `data.json` lists how
  many were kept and the human length of those left out.
- Fewer questions mean fewer training steps, so scores are compared within this round only.

## Run

```bash
bash scripts/pack_recipe_length_inputs.sh ROUND35_ROOT ROUND36_ROOT
ROUND=42 PROJECT=... IMAGE_FAMILY=... BUDGET_MINUTES=... bash scripts/gcp_recipe_sft.sh create
ROUND=42 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

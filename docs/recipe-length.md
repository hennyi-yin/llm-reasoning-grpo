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
- **O minus S** compares the usual and the short style of one writer. Length is the main
  difference, but the usual solutions also restate the task and sometimes use another method.

2,354 of the 6,744 questions have a matched short solution. H and S average 101 tokens on
them, and O averages 287.

## Rules

The clear score decides, averaged over three seeds, with a 95% interval from resampling
questions. The harm is base minus H. If its interval includes 0, there is nothing to explain.

| For the writer (S − H) and for the short style (O − S) | Reading |
|---|---|
| Interval above 0, all three seeds positive, at least half the harm | Most of the harm |
| The same, but less than half | A smaller part |
| Not the above, and the interval ends below half the harm | At most a smaller part |
| Anything else | Unclear |

S minus H is read as a writer effect only if the median answers of S and H after training
differ by at most 25%.

**Prediction.** The writer explains most of the harm, and length a smaller part. Round 36's
unmatched version points that way, so this is a check of that hint and not a fresh guess.

**Pilot, before the run.** Fewer questions mean about a third of round 35's training steps, so
the harm may be too small to divide. One H model with seed 42 is trained on a PC. If it scores
at least 8 points below the base model on dev (clear score, better epoch), the recipe stays as
it is. If not, every solution is shown three times per epoch in all arms, which brings the
steps back to round 35's number. The pilot looks at H and the base model only, never at S or O.

## Limits

- "Writer" covers everything but length: wording, order of steps, surprising words, and that
  own solutions were selected to be correct. This round does not say which of them matters.
- Questions with a matched short solution may be easier than the rest. `data.json` lists how
  many were kept and the human length of those left out.
- Scores are compared within this round only.

## Run

```bash
bash scripts/pack_recipe_length_inputs.sh ROUND35_ROOT ROUND36_ROOT
ROUND=42 PROJECT=... IMAGE_FAMILY=... BUDGET_MINUTES=... bash scripts/gcp_recipe_sft.sh create
ROUND=42 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

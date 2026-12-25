# Round 43: do human solutions still hurt when written out in full?

**Status: rules written before any data was built and before the run.**

[Round 42](recipe-length.md) compares human solutions, the model's own short ones and its
usual long ones. One combination is missing: the human's steps at full length. Without it, a
short solution and a human plan cannot be told apart fully.

Two published results frame the question. In
[SimpleRL-Zoo](https://arxiv.org/abs/2503.18892), SFT on short solutions before RL lowered the
final accuracy. In [another study](https://arxiv.org/abs/2502.20122), SFT on a model's own
answers with about 30% fewer tokens kept accuracy. So the size of the cut may matter.

## Design

The questions come from round 42's set. A question is used if it has all four solutions.

| Arm | Solutions | Length |
|---|---|---|
| H | human | short |
| E | the human's steps, written out by the model | within 20% of O for each question |
| M | the model's own | 70% of O, within 10% of that target for each question |
| O | the model's own usual ones | long |

- **E.** The model sees the question and the human solution without its last line, and explains
  every step in full sentences. Eight samples are drawn. A sample counts if its answer is
  correct, every result the human calculates appears in it in the same order, and it does not
  mention rewriting. The one closest to O's length is used.
- **M.** The closest of the model's own usual and short samples from rounds 35 and 36.

The recipe is round 42's, with seeds 42, 43 and 44 and no GRPO. If fewer than 1,800 questions
are left, every solution in every arm is shown the same whole number of times per epoch, so
that an epoch has at least 1,800 rows. Fewer than 900 questions stop the round.

## Rules

The clear score on the 1,201 GSM1k questions decides, averaged over three seeds, with a 95%
interval from resampling questions. The harm is base minus H. If its interval includes 0,
there is nothing to explain. Each difference below gets round 42's reading: most of the harm,
a smaller part, at most a smaller part, or unclear.

| Difference | Question |
|---|---|
| **E minus H** (primary) | How much of the harm goes away when the steps are written out? |
| O minus E | How much do the human's steps still cost at full length? |
| O minus M | Does a mild cut already do harm? |

E minus H is read as a length effect only if the median answers of E and O after training
differ by at most 25%.

**Prediction.** E minus H is most of the harm, and O minus M is at most a smaller part.

## Limits

- E keeps the human's steps but uses the model's words, so E minus H changes the wording as
  well as the length. Round 42's short solutions by the model show what its words do alone.
- Longer solutions also give more training text per question.
- The check of the steps looks at calculated results only.
- Questions where the model can follow the human's steps may be easier than the rest.
  `data.json` lists how many were kept and the human length of those left out.
- Scores are compared within this round only.

## Run

```bash
python -m src.recipe_expand sample --round42 ROUND42_ROOT   # needs a GPU, about 8 GB
bash scripts/pack_recipe_expand_inputs.sh ROUND35_ROOT ROUND36_ROOT ROUND42_ROOT
ROUND=43 PROJECT=... IMAGE_FAMILY=... BUDGET_MINUTES=... bash scripts/gcp_recipe_sft.sh create
ROUND=43 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

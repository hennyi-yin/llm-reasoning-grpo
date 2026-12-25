# Round 43: does length matter, or the reasoning written in it?

**Status: rules written before any training.** A first design had the model write out the human
steps in full. It was dropped before training: on most of its questions the model's own usual
solution already calculates the human's results in the same order, so the new arm would mostly
have repeated the usual solutions. The questions and samples were counted, but nothing was
trained or scored. The first opening for arm P gave advice such as checking each step. It was
replaced before training by one without advice.

[Round 42](recipe-length.md) compares short and usual solutions. A usual solution has more
tokens and also more written reasoning, and round 42 cannot tell these apart. Both matter
in published work:

- [Trained filler tokens](https://arxiv.org/abs/2404.15758) without meaning can replace a chain of
  thought on some algorithmic tasks, but learning to use them is hard.
- For large models, the gain from a chain of thought
  [does not seem to come from the extra tokens alone](https://arxiv.org/abs/2307.13702).
- SFT on a model's own answers with about 30% fewer tokens
  [kept average accuracy](https://arxiv.org/abs/2502.20122), so a mild cut may do no harm.

## Design

The questions come from round 42's set. A question is used if it has a middle-length solution.

| Arm | Solutions | Length |
|---|---|---|
| H | human | short |
| P | human, after one fixed opening without advice or anything about the question | about O's on average |
| M | the model's own | 70% of O, within 10% of that target for each question |
| O | the model's own usual ones | long |

- **P.** The opening is in `configs/recipe_filler.yaml` and is the same in every solution. The
  build stops if the mean lengths of P and O differ by more than 10%.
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
| **P minus H** (primary) | How much of the harm goes away with length that has no reasoning in it? |
| O minus P | How much is still missing at equal length? |
| O minus M | Does a mild cut already do harm? |

P minus H is read as an effect of length only if the median answers of P and O after training
differ by at most 25%.

**Prediction.** P minus H is not most of the harm, O minus P is, and O minus M is at most a
smaller part.

## Limits

- O minus P also changes the writer, not only the reasoning. Round 42 measures the writer at
  equal length.
- The filler stands before the solution. Filler between the steps could act differently, and so
  could another text.
- Two thirds of P's training text is the fixed opening, so the human part carries less weight in
  the loss than in H. P could then do better only because it was trained more weakly. Round 35's
  arm with a 20 times lower learning rate on human solutions shows what weaker training does.
- So a flat result is the easy one to read: length alone does not help. If P does recover the
  harm, that needs a follow-up before it is called an effect of length.
- An opening of plain sentences may itself move the model towards its usual style. If P recovers
  the harm, this round cannot say whether the length or that style did it.
- Questions with a middle-length solution may be easier than the rest. `data.json` lists how
  many were kept and the human length of those left out.
- Scores are compared within this round only.

## Run

```bash
bash scripts/pack_recipe_filler_inputs.sh ROUND35_ROOT ROUND36_ROOT ROUND42_ROOT
ROUND=43 PROJECT=... IMAGE_FAMILY=... BUDGET_MINUTES=... bash scripts/gcp_recipe_sft.sh create
ROUND=43 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

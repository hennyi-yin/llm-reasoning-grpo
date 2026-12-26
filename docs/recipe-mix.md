# Round 44: can GRPO repair very short solutions, and does a small share of long ones help?

**Status: rules written before any training.**

[Round 42](recipe-length.md) compares very short and usual solutions by the same writer, but
only after SFT. This round adds the missing GRPO step (arm S). It also tests a simple fix
(arm X). A [free check](length-signal.md) asks whether GRPO's reward favors longer answers. If
GRPO only strengthens what the model already samples, a few long solutions in SFT may be
enough to keep long answers available to it.

Related work: [SimpleRL-Zoo](https://arxiv.org/abs/2503.18892) already reports that SFT on
short solutions before RL can hurt. It doesn't compare lengths for one writer on the same
questions, which is what arm S adds.

Added while the run was in progress, without changing the design or the rules:

- The idea behind arm X is not new. A [study of mixtures of short and long
  sequences](https://arxiv.org/abs/2510.11495) gave Llama 3.2 3B a GSM8K mix in SFT where only 5%
  of the samples kept their reasoning. GRPO then made the rare long answers common. Its short
  samples have no reasoning at all, and its long ones are the human solutions, which are our
  short ones.
- Longer is not always better. In [small models](https://arxiv.org/abs/2506.07712), SFT on a
  limited number of long chains of thought also lowers accuracy.

## Design

Both arms go through the unchanged 600-step GRPO recipe with seeds 43 and 44.

| Arm | SFT solutions | Questions |
|---|---|---|
| S | the model's own very short ones (trained in round 42) | round 42's 2,354 |
| X | human, with a random 10% replaced by the model's own usual ones | 6,744 |

Nothing is trained twice. For the same seeds, round 37 supplies GRPO alone and the model's
own usual solutions, and round 38 supplies human solutions (arm A) before and after GRPO. In arm
X the seed also draws the 10%.

## Rules

The clear score on the 1,201 GSM1k questions decides, averaged over the seeds, with a 95%
interval from resampling questions. The strict score is reported beside it.

**S (primary).** The harm is S minus GRPO alone, before and after S's own GRPO.

| Outcome | Reading |
|---|---|
| Interval before GRPO above -3 points | No harm to repair |
| Interval after GRPO above -3 points | Repaired |
| Interval after GRPO below 0, both seeds negative, at least half the harm gone | Partly repaired |
| The same, but less than half gone | Not repaired |
| Anything else | Unclear |

**X.** The question is whether GRPO gains more after the mix than after human solutions alone:
(X after minus X before) minus (A after minus A before). "Gains more" needs an interval above 0
and both seeds positive. X also gets the table above.

The mean length of GRPO's own samples is reported per 100 steps. It shows whether GRPO
lengthens the answers, but decides nothing. A mean barely moves if only a tenth of the answers
are long, so the report also counts long final answers before and after GRPO, and how many of
them are right. Long means at least 70% of the untrained model's length on the same question.

**Predictions.** S is not repaired. X gains more from GRPO than human solutions do, and
more of its answers are long after GRPO than before, but it is at most partly repaired. We are
fairly sure of the first and unsure of the second.

## Limits

- One model, one dataset, two seeds. The interval does not cover variation between seeds.
- S was trained on fewer questions than the model's usual solutions in round 37, and so with
  fewer SFT steps. S against GRPO alone is the clean comparison. S against round 37's usual
  solutions is not, and is not reported.
- X changes both the length and the writer of 10% of the solutions. If X helps, this round can't
  say which of the two did it. That needs an arm with 10% of the model's own very short solutions.
- There is one amount of SFT and one share of long solutions, so this round can't say how much of
  either is best. It also doesn't test why published results on SFT before RL disagree.
- X could start better than A before GRPO. That is why the gain is compared, but a better
  start also leaves less room to gain.
- 600 GRPO steps. Longer training could still repair S.

## Run

The launcher sends the code with the inputs, so the machine doesn't need access to the repository.

```bash
bash scripts/pack_recipe_mix_inputs.sh ROUND35_ROOT ROUND37_ROOT ROUND38_ROOT ROUND42_ROOT
ROUND=44 PROJECT=... IMAGE_FAMILY=... BUDGET_MINUTES=... bash scripts/gcp_recipe_sft.sh create
ROUND=44 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

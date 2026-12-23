# Round 36: length controls, then GRPO on the model's own solutions

**Status: frozen design, not yet run.** [Round 35](recipe-sft.md) found that SFT on
human solutions lost 67 of 500 dev questions against base on the clear score, and
that SFT on the base model's own correct solutions (arm C) did not. Two questions
remain. Arm C also trained on three times as many answer tokens, so length could be
the cause. And round 35 stopped before GRPO.

## Part 1: two length controls

Both use round 35's questions, the standard prompt, learning rate 1e-4, two epochs,
seed 42 and the original LoRA. Each keeps the epoch with more strict-correct dev
answers, with ties going to the earlier one.

| Arm | Training solutions | What it matches to human arm A |
|---|---|---|
| E | Arm C's solutions for a random subset of questions | Total answer tokens. It has fewer questions and fewer steps. |
| F | The base model's own solutions, sampled with a request to be brief | Length of each answer. Of eight samples, the correct one nearest the human length is kept. |

An arm "recovers" if it regains at least half of arm A's clear-score loss against base.

- **E recovers:** the larger number of training tokens is not needed for the gain.
- **F recovers:** short targets are not the cause; the human wording is the likelier one.
- **F does not recover:** brevity itself is costly, and round 35's conclusion must be narrowed.

F is a length match only if its mean target is within 25% of the human mean. `data.json`
records this, and F is not interpreted as a length control otherwise. F's prompt
differs from its training prompt, and brief samples are correct on easier questions
more often, so its question set can be smaller.

## Part 2: GRPO from arm C

Arm C's round 35 checkpoint is merged into base. GRPO then runs for 600 steps with
the settings of `configs/grpo.yaml`; only the starting model and paths differ. The
checkpoint is the best of 12 on strict dev accuracy, earliest on ties.

The final comparison uses GSM1k: 1,201 questions with no overlap with GSM8K, greedy
decoding, up to 1,024 tokens. Base, arm C, direct GRPO-400 and arm C + GRPO answer
all of them on the same machine. The primary result is **arm C + GRPO minus direct
GRPO, strict score, paired 95% interval**:

| Interval | Verdict |
|---|---|
| Entirely above 0 | Better |
| Entirely below 0 | Worse |
| Includes 0, lower end above -3 points | Matches within the margin |
| Anything else | Inconclusive |

## Method of analysis

Following "Single Image Haze Removal Using Dark Channel Prior": state one simple
regularity, check it on many samples, use it, and say where it fails. The regularity
is round 35's: a correct solution uses every number in the question. It explained
about 20 of arm C's 76-question gain, so it is a partial explanation. It is counted
again for every run here, on dev and on GSM1k.

**Prediction, recorded before the run:** arms that recover use all the numbers more
often than arm A. An arm that recovers without this rejects the explanation for that arm.

## Limits

One seed per arm. GSM1k was already read in earlier rounds for other models, so it is
not an untouched test, but nothing here is selected on it. GRPO's gain depends on one run.

## Run

```bash
bash scripts/pack_recipe_controls_inputs.sh ROUND35_ROOT  # writes recipe-controls-inputs.tar.gz
ROUND=36 PROJECT=... IMAGE_FAMILY=... bash scripts/gcp_recipe_sft.sh create
ROUND=36 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

The VM waits up to an hour for the upload and checks its hash. `status`, `resume`,
`fetch` and `delete` work as in round 35, with the same 480-minute limit. On a local
GPU, unpack the inputs in the repository root and run `scripts/recipe_controls_host.sh`.

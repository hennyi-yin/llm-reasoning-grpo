# Round 40: does SFT before GRPO help only when GRPO alone has nothing to learn from?

**Status: design and predictions written before the run.**

On Qwen2.5-1.5B-Instruct, SFT on human GSM8K solutions before GRPO gave 63.91% on the
GSM8K test, against 74.37% for GRPO alone. A
[study of OLMo-2-1B](https://arxiv.org/abs/2611.26756) reports the opposite: 60.71% with
human solutions first and 35.00% for GRPO alone.

**Explanation to test.** GRPO learns by comparing eight answers to one question, so it
needs questions where some answers are right and some are wrong.
[Another study](https://arxiv.org/abs/2610.04928) of OLMo-2-1B found 0.08% right answers at
the start without examples in the prompt, and almost no learning. With three examples it
started at 18% and learned. Human-solution SFT may therefore help only by getting GRPO
started. If the prompt already does that, SFT should bring no gain.

## Design

The start is OLMo-2-0425-1B without instruction tuning, seed 42, 300 GRPO steps per route.

| Route | Before GRPO | Prompt |
|---|---|---|
| Z | nothing | the question, no examples |
| S | nothing | three worked examples, then the question |
| H | SFT on the 6,744 human solutions, as round 35 arm A | as Z |

- **Prompt.** Plain text: `Question: ... Answer:`, with our usual instruction after the
  question. The three examples are human training solutions with a boxed answer, drawn at
  random with seed 42 before any result.
- **Reward.** A correct boxed answer only. The 0.1 format reward of the earlier rounds could
  teach Z the format and hide the effect. It is logged and has no weight.
- **End of an answer.** The end token, or the text `Question:`, because an untuned model goes
  on to invent the next question. In training each sampled answer is cut there before scoring
  and before the update.
- Everything else, including the learning rate of 1e-5, is the GRPO recipe of the earlier rounds.

**Gate, before any training.** Eight samples at temperature 1 on 200 dev questions, for both
prompts. The run goes on only if Z is right in under 2% and S in at least 10% of samples. The
share of questions with both right and wrong answers is reported too.

Each model is scored once on the 1,201 GSM1k questions with its own prompt, GRPO models at step
300. The strict (boxed) score decides. The clear score, boxed share, median length and rewards
by step are reported beside it.

## Predictions

- **P1.** H beats Z (95% interval above zero).
- **P2.** H does not beat S (interval of H minus S not above zero).
- **P3.** Z ends under 5% strict, and S gains at least 10 points over its own start.

**The explanation fails** if P1 or P2 fails. If P1 holds but Z boxes more than 95% of its
answers, Z did not stall for lack of a signal and that part is wrong. If the interval of H minus
S includes zero, H is "not shown to beat" S, which does not mean equal.

## Limits

- H and S differ in the prompt as well as in SFT, also when they are scored.
- One seed and one model.
- The prompt and reward of the conflicting study are not reported, so this shows a possible
  cause of its result, not the cause.
- The learning rate is fixed. If Z stalls while S learns, a lower rate is not needed for a
  stall, but it could still have contributed in that study. If Z learns, the rate is the lead again.
- The three example questions also appear among S's 6,973 training questions.

## Run

```bash
bash scripts/pack_recipe_olmo_inputs.sh ROUND35_ROOT
ROUND=40 PROJECT=... IMAGE_FAMILY=... BUDGET_MINUTES=... bash scripts/gcp_recipe_sft.sh create
ROUND=40 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

`scripts/recipe_olmo_pack.sh` on the machine collects whatever has finished.

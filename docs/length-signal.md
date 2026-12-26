# Could GRPO make short answers longer again?

**Status: rules written before the measurement.**

SFT on short solutions teaches short answers. GRPO could undo that, because it rewards whatever
is right more often. It can only do so if two things hold, and both can be measured without
training:

1. **Long answers are tried.** GRPO learns from its own samples, eight per question. If none of
   them is long, there is nothing to reward.
2. **Longer answers are right more often than shorter ones to the same question.** Otherwise the
   reward does not favour length, even when long answers appear.

## Measurement

The 500 dev questions, 32 samples each with GRPO's sampling settings (temperature 1, at most 512
tokens), from the original model and from round 35's model after SFT on human solutions, which
is where GRPO starts. An answer is **long** if it has at least 70% of the original model's
median length for that question.

- Share of groups of 8 with at least one long answer, computed from the 32 samples.
- **Push:** for each question with both right and wrong samples, the mean log length of the
  right ones minus that of the wrong ones. This is the direction in which the reward moves the
  length. It is averaged over questions, with a 95% interval from resampling them, once with
  all samples and once without those cut at the limit.

| Groups with a long answer | Push | Reading |
|---|---|---|
| Under 10% | any | GRPO hardly ever sees a long answer |
| 10% or more | interval not above 0 in both versions | Long answers are seen but not rewarded |
| 10% or more | interval above 0 in both versions | The reward favours length from the start |

**Prediction.** Under 10% of groups have a long answer.

## Limits

- It describes the start of GRPO, not what happens later in training.
- One model and one seed.
- A right answer can be longer for other reasons, such as an extra check, so a push does not
  prove that length causes it.

## Run

```bash
python -m src.length_signal --round35 ROUND35_ROOT --round37 ROUND37_ROOT   # one GPU, about 8 GB
```

## Second check: the two writers of round 42

The same measure on round 42's models H (human solutions) and S (the model's own very short ones),
seeds 43 and 44. They share the questions and the length. The original model's samples are reused, and still decide what counts as long.

The main number is the push of S minus the push of H, on questions that have both, with a 95%
interval over questions. The report also has the share of questions with both right and wrong
samples, because GRPO learns only from those.

H and S are the epochs that round 42 scored: epoch 1 for H and epoch 2 for S, in both seeds. So S
had twice the SFT steps, and S minus H mixes the writer with the amount of SFT. A second comparison
uses E, which is H at S's epoch. Only the writer differs between S and E. This was noticed and
added before any sample.

**Prediction**, written before any sample: S minus H is above 0 for both seeds. The same is expected
for S minus E. If only S minus H is above 0, the writer isn't shown to be the cause. If neither is, a
reward for length doesn't explain why GRPO would treat the two models differently.

```bash
python -m src.length_signal_writer --round42 ROUND42_ROOT --base FIRST_CHECK/base.json
```

# Is it the surprising words, or only the shorter answers?

**Status: rules written before these measurements.**

[Round 37](recipe-seeds.md) compares two masks on the same human solutions. M leaves out of
the loss the words that the base model finds surprising. R leaves out as many random others.
A mask can also change how long the trained model's answers are. If M scored higher and wrote
more, "surprising words do the harm" and "short answers do the harm" would both fit. These two
checks separate them and need no training.

## Check 1: the gap at equal length

From saved answers to the same questions, compare M with R in two ways:

- fit a line of M minus R against the log ratio of their answer lengths, and read it at ratio 1;
- keep only the questions where the two lengths differ by at most 20%.

| At equal length | Reading |
|---|---|
| Interval above 0 and at least half the full gap | Length does not carry it |
| Interval entirely below half the full gap | Length may carry it |
| Anything else, or the two ways disagree | Unclear |

It runs on round 37's dev answers (seed 42), and on round 38's GSM1k answers before GRPO
(seeds 43 and 44) once that round has finished. Round 38 trains the SFT step again for each seed.

Weakness: nobody set the length here. A model that is lost may also ramble, or stop early.

## Check 2: ask for another length

The base model and the seed 42 models A, M and R answer the 500 dev questions with three
instructions: the usual one, one that asks for as few short lines as possible (from
round 36), and one that asks for every step to be explained.

- **Short M.** If M, asked to be brief, writes at most 1.25 times R's median length, compare it
  with R under the usual prompt. Same table as above.
- **Detailed R.** If R, asked for detail, reaches 80% of M's usual median length: a gain of at
  least half the gap, with an interval above 0, means that length or the new prompt helps. An
  interval entirely below half the gap means that writing more is not enough.
- The base model shows what brevity costs without any SFT.

Weakness: the models were trained with the usual instruction. Another one may also weaken what
SFT taught, so a gain for detailed R does not single out length. Short M is the cleaner test.

## What follows

If round 37's gap is not carried by length in both checks, no new training is needed for this
question. If the checks disagree or are unclear, the smallest training control is a set of
the model's own short solutions, matched to the human ones in length, with three seeds.
Round 36 tried this once, and its solutions were 25.3% longer than the human ones, just over
its preset limit of 25%.

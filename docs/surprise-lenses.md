# Three explanations for the harm from human solutions

**Status: definitions and predictions written before running these checks.** They only
read saved results. Nothing is trained and no cloud machine is used. The code is
`src/surprise_lenses.py`.

What was already known when this was written, so the predictions are not fully blind:
human solutions have the larger share of surprising tokens on 99.5% of questions, but on
79% when the own-brief solution has a similar length; surprising tokens are mostly
phrasing and rarely digits; and the gap between base and SFT had been looked at by how
many numbers the question contains.

## 1. The worst token in each passage (dark channel prior)

He, Sun and Tang take the *minimum* over a patch, not the average. The matching
statistic is the *largest* surprise in each sentence, averaged over the sentences of a
solution. The shared closing line with the boxed answer is left out.

- **1a.** For human against own solutions, the statistic is larger for the human one on at
  least 99.5% of questions, the figure for the share.
- **1b.** For human against own-brief solutions within 10% in length, it is larger for the
  human one on at least 84% of questions, 5 points above the share's 79%. The share is
  recomputed without the closing line, and the statistic must beat that too.
- **Check on the check.** A longer sentence has a larger maximum by chance. The same
  comparison is repeated on fixed windows of 16 tokens. If only the sentence version
  passes, sentence length is the likelier reason.

## 2. Errors that build up over steps (imitation learning)

A model trained to copy may drift a little at each step. The number of calculations
marked in the official GSM8K solution stands in for the number of steps. Scores are the
clear score.

- **2a.** On the 1,319 test questions, the loss from base to SFT grows with the number of
  steps: the slope's 95% bootstrap interval lies above zero.
- **2b.** This is more than difficulty. Harder questions can widen a gap in points even
  when training does the same damage everywhere, so the steps-by-model interaction in
  log-odds must also lie below zero with its 95% interval.
- **2c.** On the 500 dev questions, the slope is larger for the human-trained model (A)
  than for the own-trained one (C), with a 95% interval above zero.

If 2a holds and 2b fails, the data do not separate building up from plain difficulty.

## 3. Skipped calculations (information theory)

A *jump number* in a human solution is a number that is not in the question, has not
appeared earlier in the solution, and does not directly follow an equals sign. It stands
in for a calculation done out of sight.

- **3a.** Sentences with a jump number have at least 1.5 times the surprising share of
  sentences without one.
- **3b.** Sentences with a jump number hold at least half of all surprising tokens.

If both fail, the surprise is spread over the wording and not over skipped steps. The
report also gives the share of surprising tokens in the first two tokens of a sentence
and the most common surprising tokens. Constants such as 7 days a week or 100 percent
count as jumps, so the number of jumps is too high rather than too low.

A pass here is a correlation. Only training runs can show a cause.

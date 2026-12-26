# Did SFT erase the skill, or only change how answers start?

**Status: rule written before the run.** The three extra openings were added after review
and also before any run. Inference only, on the 500 dev questions. The
code is `src/first_words.py`.

**Explanation to test.** SFT on human solutions switches the model into a terse style and
leaves the base model's problem solving in place. If so, starting the human-trained
model (round 35 arm A) with the first few words of the base model's answer should bring
the accuracy back.

**Setup.** Each answer starts with the first 4, 8, 16 or 32 tokens of the *other* model's
saved dev answer to the same question, and the model continues greedily. As controls,
both models are also started with 16 tokens of their *own* answer. The total length limit stays at 1,024 tokens. Scores are the clear score.

**A start can give the solution away.** A start is *clean* if it has no equals sign and no
number that is missing from the question. Every comparison is also reported on the
questions with clean starts only.

**Style or plan?** The base model's real opening also carries its plan, so a recovery
alone would not show that only the style changed. Arm A therefore gets three more
openings of up to 16 tokens in the base model's style:

- **fixed**, the same for every question: "To solve this problem, we need to follow these
  steps one at a time:"
- **own question**: the base model's real opening
- **other question**: the base model's opening for a different question, paired at random

The last two are cut before any equals sign or any number that is not in the question.
If the own-question opening helps, and both others recover at least half as much with
intervals above zero, the style is what helps. If neither does, it is the plan. One of
two is mixed.

**Decision rule.** Recovery is the gain of A over its own-start control, divided by the
gap between the two own-start controls on the same questions. The main length is 16.

| Result at 16 tokens | Reading |
|---|---|
| Recovery at least 50%, the gain's 95% interval above zero, and both also true on clean starts | The skill was still there; the start of the answer steers it |
| Recovery under 25% at both 16 and 32 tokens | The style-switch explanation is wrong |
| Anything else | Partial or unclear |

The reverse direction is read the same way: if the base model started with A's words
loses at least 50% of the gap, with an interval below zero, on clean starts too, then the
terse opening is enough to cause the harm.

**Limits.** The base model's opening may carry a useful plan even without numbers, which
the three extra openings are there to check. A recovery shows the skill can be reached, not that
SFT left it untouched. Only one trained model is tested, and its epoch was chosen on these
same questions.

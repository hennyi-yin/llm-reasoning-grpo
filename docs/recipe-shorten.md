# Round 45: which cut of a human solution does harm, fewer words or fewer steps?

**Status: rules written before any training.**

[Round 42](recipe-length.md) compares short and usual solutions by one writer. Its short solutions
have fewer words and also fewer written steps. This round separates the two on human solutions,
where a script can make each cut. The question and the human's plan stay the same.

Related work, as far as we searched:

- [SFT on equations only](https://iclr.cc/virtual/2026/10017426) with an 8B Llama model scored lower
  on GSM8K than normal fine-tuning, which scored lower than no fine-tuning.
- Models can [learn to skip steps](https://arxiv.org/abs/2411.01855) or
  [work them out internally](https://arxiv.org/abs/2405.14838), but these papers shorten the
  solutions little by little.
- [TokenSkip](https://arxiv.org/abs/2502.12067) leaves out the least important tokens of a model's
  own solutions, and a cut of 40% costs a 14B model little.

## Design

| Arm | Solution | Example |
|---|---|---|
| H | human | Half is 48/2 = 24 clips. In total she sold 48 + 24 = 72 clips. |
| W | fewer words: earlier calculations stand alone, the last sentence is kept | 48 / 2 = 24. In total she sold 48 + 24 = 72 clips. |
| T | fewer steps: only the last sentence, with the earlier calculations put into it | In total she sold 48 + (48 / 2) = 72 clips. |

W and T end with the same sentence and use the same numbers and operations. They differ only in
whether the intermediate results are written.

The cuts use the calculation marks that GSM8K's authors left in each solution. A question is used
only if the cut is safe:

- every calculation is marked, plain arithmetic and correct, and every number in it is explained
- every earlier result is used later, and none could be mistaken for another number
- the last sentence doesn't give an earlier result away
- the combined expression gives the right answer

Among the questions with the same number of steps (2 to 8), the half with the longer human
solutions is kept. Picking by length alone would pick questions with more steps.

The recipe is round 42's, with seeds 42, 43 and 44 and no GRPO. As in round 43, solutions are
shown more than once per epoch if fewer than 1,800 questions are left. Fewer than 1,200 questions,
or a mean length of T more than 20% away from W's, stop the round.

## Rules

The clear score on the 1,201 GSM1k questions decides, averaged over three seeds, with a 95%
interval from resampling questions.

| Difference | Question |
|---|---|
| **W minus T** (primary) | Does leaving out written steps do harm? |
| H minus W | Does leaving out words do harm, when every calculation stays? |
| (W minus T) minus (H minus W) | Which cut is worse? |

A cut does harm if the interval is above 0 and all three seeds agree. There is no harm above the
margin if the upper end is below 3 points. Anything else is unclear.

**Prediction.** Both cuts do harm, and leaving out steps is the worse one.

## Limits

- H is long only next to the other solutions that can be cut safely. Those are shorter than the
  rest, so H is about as long as an average GSM8K solution, and much shorter than the model's own
  usual ones. H itself may do harm. The round shows what each cut adds, not that long human
  solutions are safe.
- T is somewhat shorter than W, because the results it leaves out take up tokens.
- T also changes the look of the last expression, which has brackets. A long bracketed expression
  may be harder to copy, not only harder to work out.
- In W the last sentence keeps its words, so this isn't the test of equations alone.
- Questions that can be cut safely may be easier than the rest.
- SFT only. A cut that does harm here may still be repaired by GRPO.
- Scores are compared within this round only.

## Run

```bash
bash scripts/pack_recipe_shorten_inputs.sh ROUND35_ROOT
ROUND=45 PROJECT=... IMAGE_FAMILY=... BUDGET_MINUTES=... bash scripts/gcp_recipe_sft.sh create
ROUND=45 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

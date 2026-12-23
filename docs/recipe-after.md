# Round 38: does leaving out surprising tokens still help after GRPO?

**Status: design written before the run, which has not started.** The arms in
`configs/recipe_after.yaml` are the ones that will run. On dev,
[round 37](recipe-seeds.md) tested whether SFT on human solutions does less harm when
the tokens the base model finds surprising carry no loss. That says nothing about the
model after GRPO, which could erase the difference. A
[study of OLMo-2-1B on GSM8K](https://arxiv.org/abs/2611.26756) found that accuracy
after SFT is essentially uncorrelated with accuracy after GRPO. It corrupted the
correctness of the solutions and trained GRPO to saturation. Here all solutions are
correct, the wording differs, the starting model is already strong, and GRPO is short.

Masking or down-weighting such tokens before RL is not a new method:
[PriFT](https://arxiv.org/abs/2606.09396) and
[EKSFT](https://arxiv.org/abs/2605.29303) both report better results after RL. The open
question here is whether the *source* of the solutions decides if SFT before GRPO beats
GRPO alone, with arm M as the check on why.

## Arms

Each arm trains on the same 6,744 human solutions at learning rate 1e-4 for two epochs,
is merged, and goes through the unchanged 600-step GRPO recipe.

| Arm | Reply tokens without loss in SFT |
|---|---|
| A | None, the original recipe |
| M | The surprising ones (above 2.5 nats) |
| R (optional) | The same number per solution, random among the others |

Seeds 43 and 44, as in round 37. Its own-solution and direct GRPO results for the same
seeds complete a five-way comparison. The seed also redraws arm R's random tokens.

## Decision rules

The final set is the 1,201 GSM1k questions. The primary comparison is **M minus A on the
clear score**, before and after GRPO, averaged over seeds with a 95% interval from
resampling questions. The clear score is primary because M is not forced to box its
answer. The strict score is reported beside it.

| Outcome | Verdict |
|---|---|
| Interval after GRPO above 0, both seeds positive, at least half the SFT gap kept | Survives |
| The same, but less than half kept | Shrinks but survives |
| Upper end after GRPO below half the SFT gap, and not surviving | Erased |
| Anything else | Inconclusive |

If arm R is run, M minus R uses the same rules and shows whether the choice of tokens matters, not just
their number. Every SFT-then-GRPO run is listed before and after. Points this few that
are not independent cannot support a correlation claim, so none is computed.

## Limits

- One model, one dataset, two seeds. The interval does not cover variation between seeds.
- 600 GRPO steps. An SFT gap could still close with longer training, so the dev curves of
  all 12 checkpoints are kept to show whether an arm is still rising.
- GSM1k has been read in earlier rounds. Nothing here is selected on it.

## Run

```bash
bash scripts/pack_recipe_after_inputs.sh ROUND35_ROOT SURPRISE_ROOT ROUND37_ROOT
ROUND=38 PROJECT=... IMAGE_FAMILY=... BUDGET_MINUTES=... bash scripts/gcp_recipe_sft.sh create
ROUND=38 PROJECT=... bash scripts/gcp_recipe_sft.sh upload
```

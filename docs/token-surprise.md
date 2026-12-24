# Why do human solutions hurt? The surprising-token check

**Status: predictions recorded before the measurement was run.**

SFT on human GSM8K solutions costs this model accuracy, and SFT on its own correct
solutions does not. This check follows the four steps of "Single Image Haze Removal
Using Dark Channel Prior": find one simple regularity, check it on many samples, use
it, and say where it fails.

**Regularity.** Almost every token of a solution the base model wrote itself is
unsurprising to that model. Human solutions contain many surprising tokens. A token is
surprising if the base model gives it a negative log-probability above 2.5 nats
(probability below about 8%) in its training context. The threshold was fixed before any
measurement and is not tuned here.

*Correction, 24 December: this page first said that the threshold comes from
[earlier work on forgetting](https://arxiv.org/abs/2501.14315). That was a mix-up of units.
That paper masks tokens above a perplexity of 2.5, which is 0.92 nats, and so masks many more
tokens. The threshold used in this project has always been 2.5 nats.*

**Explanation to test.** To fit a surprising token, SFT must push the model away from
what it already does well. Unsurprising tokens change it little.

**Predictions, before measuring:**

1. Human solutions have the larger surprising share on at least 90% of questions.
2. The order of the sources by surprising share is the reverse of their dev accuracy:
   human (361) above own brief (409) above own (439).
3. Prediction 1 still holds among questions whose two solutions differ by at most 10%
   in length, so it is not length in disguise.

If prediction 1 or 2 fails, the regularity is dropped as an explanation. If all hold, it
is still only a correlation over a few models. The test is to train on human solutions
with the loss removed from surprising tokens, against a control that removes the same
number of random tokens.

**Known weak points.** The own solutions were sampled at temperature 0.7, so low
surprise is partly built in; what matters is whether it predicts accuracy. The brief
solutions were sampled under a different prompt from the one used here and in training.

# Many pretrained ImageNet models on information-matched corruptions

Written on 4 December 2026, before the runs. Applied by `dec4/analyze.py`, which was also written before the runs and tested
on synthetic results only. Model set: `dec4/models.json`, chosen by the rule in `dec4/select_models.py`.

**Background.** Six models evaluated in October suggested that (i) the two members of a matched fog pair, which have the same
Bayes risk, rank models almost unrelatedly at v = 0.042, and (ii) transformers lead on the diffusion member but not on the
drift member. This run tests both on new models. The two ResNet-50 weights that were among the six are evaluated but excluded
from rules 1 to 3.

**Design.** 56 models (14 transformers, 26 convolutional networks, 16 recipes of one ResNet-50), the same 10,000 ImageNet
validation images as before, the same noise draw for every model. Conditions: the paper's fog pairs (float32, unclipped, haze
point 1); the same pairs with haze point 0.5, clipped to [0, 1] and stored in 8 bits, also mapped back by the known map;
ImageNet-C contrast at severities 1 to 5 (official function, JPEG quality 85), also with the known contrast change undone.
A model is informative at v if both members' errors are below 0.95 and more than 0.01 above its clean error. A model whose
clean error exceeds its published one by more than 0.05 is dropped as wrongly loaded.

**Rule 1 (ranking).** Kendall's tau between the rankings of the informative models on the two members.
- "generalizes": tau at least 0.8 at v = 0.0025 and at most 0.5 at v = 0.042 (or, with fewer than 30 informative models there,
  at the largest v with at least 30);
- "partly": tau falls by at least 0.2;
- "does not generalize": otherwise.

**Rule 2 (transformers against convolutional networks).** At v = 0.042, the difference in error (transformer minus
batch-normalized convolutional network) at equal clean error, by least squares, with a bootstrap over models.
- "reverses": at most -0.05 on the diffusion member and at least +0.05 on the drift member, both 95% intervals excluding zero;
- "depends on the corruption": the two differences differ by at least 0.10, with an interval above zero;
- "does not change": otherwise.

**Rule 3 (stored images).** "Same outcomes" if rules 1 and 2 give the same outcomes on the 8-bit grey-fog pairs.

**Rule 4 (ImageNet-C contrast, severity 5).** "Mostly reversible" if undoing the known contrast change removes, in the median
model, at least half of the error the corruption adds.

**Reported outside the rules:** certified avoidable error on the stored drift images, the ranking among the ResNet-50 recipes,
and the other v and severities.

**Reporting.** Every outcome is reported. If rule 1 gives "does not generalize" or rule 2 "does not change", the paper's
ranking claim is limited to the six models.

# Blur pair at the standard budget, and the augmentation check (decision rules written before the runs, 27 October 2026)

English translation of the internal run plan `oct27/PLAN.md` (not archived), fixed before any run of this test.
No external timestamp.

**Question.** Is the blur-pair ratio (how many times more error BN-adapt removes under deterministic blur than under
heat-equation blur at t = 2) a by-product of the 15-epoch recipe? Two objections are tested:
- (i) the budget: 15 epochs is short and the oracles are loose;
- (ii) the augmentation: the 15-epoch recipe draws one crop and one flip per batch.

The reference is the pre-specified single-model run of 21 October (`blur_joint`, 15 epochs, per-batch augmentation):
ratio 7.44, per seed 5.29 / 7.01 / 13.53.

**Design.** CIFAR-10, ResNet-18, seeds 1, 2, 3; jobs in `kaggle_oct27_runner/runner.py` (a copy of `kaggle_oct3_runner/runner.py`, which is left unchanged):
- `blur_joint_full`: one frozen model trained on clean images and t ∈ {0.05, 0.1} of both blurs (five points, same
  total budget), with the paper's 200-epoch recipe and per-sample crop and flip. It is evaluated frozen, with
  BN-adapt and with TENT (Adam, 1e-3) at every test severity of both blurs; its clean error is recorded.
- `blur_oracle_full_det`, `blur_oracle_full_heat`: the t = 2 oracle of each blur with the same 200-epoch recipe.
- `blur_joint_ps15`: identical to `blur_joint` (15 epochs) except for per-sample crop and flip, with its t = 2
  oracles under the same recipe.

**Primary quantity.** At t = 2, R = (error BN-adapt removes under deterministic blur) / (error it removes under
heat-equation blur), where removed error = frozen error − BN-adapt error.

**Rule (as on 21 October),** applied separately to `blur_joint_full` (budget) and `blur_joint_ps15`
(augmentation):
- "replicates": R > 1 in every seed and R ≥ 2 from three-seed means;
- "weakens": R > 1 in every seed, but R < 2 from three-seed means;
- "does not replicate": R ≤ 1 in at least one seed.

**Reported without entering the decision:**
- frozen errors at t = 2;
- the oracle-measured split (the Δ_frozen ratio and the recovered-fraction ratio);
- 200-epoch against 15-epoch oracles;
- the 200-epoch model's clean error.

**Reporting.** Whatever the outcome:
- §5.2 gets one or two sentences and the appendix a table.
- If the budget result is "replicates", the 15-epoch caveat is lifted for the blur pair. Otherwise it is stated and
  the blur claim narrowed.
  *[translation note]* The original says the caveat "15 epochs and per-batch augmentation" is lifted for the
  blur pair.
- The augmentation result goes into the footnote on per-batch augmentation in §4.3.

## OUTCOME (31 October 2026; `python oct27/summarize.py`, details in `oct27/summary.json`)

The runs finished on 27-28 October. The launching session stopped when it was closed, so the outputs of the
last four kernels were downloaded by hand on 31 October (all four COMPLETE).

**Budget (`blur_joint_full`, 200 epochs, per-sample augmentation): "replicates".**
- At t = 2 the ratio is 15.04, 13.56 and 9.80 per seed; 12.36 from the three-seed means.
- Error removed by BN-adapt: 0.430 / 0.381 / 0.423 (deterministic) and 0.029 / 0.028 / 0.043 (heat).
- Frozen error 0.774 against 0.818; the model's clean error 0.075.
- The 200-epoch oracles at t = 2 are at 0.129 (deterministic) and 0.561 (heat); the 15-epoch oracles of the
  reference run were at 0.235 and 0.541. Under deterministic blur most of the oracle's slack comes from the
  recipe; under heat-equation blur the oracle hardly changes.
- Oracle-measured split: Δ_frozen ratio 2.51; recovered fractions 0.638 against 0.130, that is 4.92.

**Augmentation (`blur_joint_ps15`, 15 epochs, per-sample): "replicates".**
- The ratio is 12.95, 9.00 and 6.09 per seed; 8.57 from the means.
- In the reference run with per-batch augmentation the ratio was 7.44.
- Clean error 0.140; split 1.94 x 4.41.

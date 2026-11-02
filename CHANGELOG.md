# Corrections log

This log was an appendix ("Corrections log") of the drafts up to 1 November 2026; it moved here unchanged in
content. Section and appendix names refer to the paper.

Each item below changed a reported result, claim or interpretation after an audit
of our own code, data or text. Six earlier errors were fixed before any result
reported here: noise clipped to [0,1] after each application, fog modelled
without noise, blur treated as dissipative although it is injective at our severities, unequal
training budgets, a dSprites testbed whose models were near chance, and an oracle
described as validated before the checks contained one.

1. **Cross-run comparisons.** BN-adapt was first taken from one run and
   TENT and EATA from another, inflating their apparent difference to as much as
   0.0166 against at most 0.0051 within the SGD run (appendix "Adaptation settings").
2. **Circular generator estimate.** The fog check first estimated the drift
   rate from analytic class means; with sample estimates the extrapolation error grew
   from 0.0021 to 0.0051.
3. **Mismatched horizons.** A drift-versus-diffusion comparison made at
   different extrapolation horizons (4x against 2x) gave a ratio of
   avoidable gaps of 17; at matched horizons it is 2.9 to 3.5.
4. **Wiener operator and regularizer.** An initial implementation, run
   before the first test of the appendix "Pre-specification record", blurred and deconvolved with
   different operators and used a fixed regularizer of 10^-2; the witness
   lost at the pre-specified severities in this implementation and in the first test.
5. **Adaptation step size.** TENT and EATA under SGD at 10^-3 were
   indistinguishable from BN-adapt, first reported as a finding; the update had been
   too small.
6. **The drift regime.** Its rising oracle was first read as slack, on the
   premise, false by the equivalence proposition (equivalent noise; Section "Reversible and dissipative parts"), that the regime is nearly
   reversible.
7. **Saturated normalization.** A Tiny-ImageNet run computed its
   normalization statistics in float32 over a transposed array. Its
   logged mean was 0.1024 in every channel, exactly 2^24/N_pix for the
   N_pix = 40,000*64*64 pixels per channel, because float32 addition stops
   increasing once a sum reaches 2^24. No result from that run is used.
8. **The Wiener failure.** We first attributed it to amplified rounding error, but
   with the selected regularizer the filter's gain
   never exceeds 50 and the regularizer suppresses most of the spectrum, so the
   outcome is inconclusive. The repeat, with the grid extended to 10^-14, met the
   prediction.
9. **DANN under heat-equation blur.** An advantage that a second run seemed to
   support at t = 1 lies within run-to-run variation once the main run counts as a third training: the variation reaches
   0.0282, and DANN's advantage is at most 0.0182.
10. **Adaptation at the matched fog pairs.** We first wrote that test-time
    adaptation leaves the joint model's gap open, and then, from changing the first
    layer's padding at inference, that zero padding accounts for part of the frozen gap.
    The open gap after adaptation is an artifact of the zero padding, and since a model
    trained with reflect padding keeps the frozen gap, within 0.010 of the zero-padded
    model, comparable to the seed-to-seed spread, the attribution to zero padding has no support
    (appendix "First-layer padding and normalization").
11. **Scope of the fog result.** It was first stated for frozen models in
    general; after the normalization ablation, whose pre-specified outcome was mixed, we
    restricted it to models with batch normalization and no per-image standardization.
    Later a pre-specified test on pretrained ImageNet models partly widened it
    again: models never trained on fog show the gap with batch or layer normalization
    (Section "Scaling to CIFAR-100, Tiny-ImageNet and ImageNet").
12. **BN-adapt batch order on ImageNet.** The ImageNet images
    were read in class order, so each batch of 200 held 20 classes, and BN-adapt's clean
    error in the first EfficientNet-B0 run was 0.569. We then shuffled the images once
    with a fixed seed and reran the three batch-normalized models. The rule uses frozen
    errors, which the rerun reproduced (the largest change in a gap was 0.005); BN-adapt
    values come from the rerun only. Swin-T was submitted after the shuffle was added, so its
    frozen results also use shuffled batches. The archived first-run scripts are the scripts
    as run, without the shuffle.
13. **The fog reversal.** Frozen-model error ranking two fog corruptions
    against the Loewner-ordering corollary (Section "Reversible and dissipative parts") came from extrapolation distance
    (appendix "Fog ablation with separate regimes").
14. **Main run.** Drafts kept the SGD run as the main run against the run plan;
    following the plan moved the blur ratio from 7.7 to 7.2, the Delta_frozen
    ratio from 2.1 to 2.3, the control's slack bound from 0.102 to 0.077, and the
    certified fog and noise oracle runs from 43 to 42 (Sections "CIFAR-10: reversible and
    dissipative blur", "Evaluating oracle reliability and certifying slack" and "Certified oracle slack
    on natural images").

Statements corrected without changing a result: two synthetic checks (one omitted
the a_min floor; one could not test the frozen side, so the unequal-prior check
was added); a reading of oracle monotonicity as telling dissipative from reversible
corruptions; descriptions of the deterministic blur as
not invertible at our severities and of heat-equation noise as largest at high frequencies;
the heat-equation noise quoted at omega^2 = 100, outside the 32x32 grid
(largest omega^2 = 19.8); a claim that the Loewner-ordering corollary shows the ablation
grids' ends destroy nearly equal information; an attribution to earlier work;
and a count of DANN's losses.

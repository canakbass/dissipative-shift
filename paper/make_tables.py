"""Generate appendix LaTeX tables directly from the raw (corrected, v2fix) result
files, so numbers in the paper are never hand-transcribed."""
import json
import math
import os
import statistics as st
from collections import defaultdict


HALF_TOL = 1e-4   # the paper's rule (Section 4.1): nearest, an exact half away from zero; see verify_claims.py


def _hu(x, nd, sign=False):
    """x rounded to nd decimals by the paper's rule and formatted; float32 halves such as
    0.01449998 count as halves."""
    r = math.copysign(math.floor(abs(x) * 10 ** nd + 0.5 + HALF_TOL), x) / 10 ** nd
    if r == 0:
        return f"{0.0:.{nd}f}"  # a rounded zero carries no sign
    return f"{r:+.{nd}f}" if sign else f"{r:.{nd}f}"


def sg(v, nd=4):
    """Signed number in math mode, so LaTeX renders a real minus sign rather than a
    plain-text hyphen."""
    return f"${_hu(v, nd, True)}$"


BASE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.environ.get("TABLES_OUT", f"{BASE}/paper/tables")   # verify_claims.py regenerates into a temp dir
os.makedirs(OUT, exist_ok=True)

fam_names = {"gauss_noise": "Gaussian noise", "blur_heat": "Heat-equation blur",
             "fog_beer_lambert": "OU fog", "gauss_blur": "Deterministic blur (control)"}

# ---------------- kill-tests: one table for the three closed-form checks ----------------
# Columns that follow from the shown ones (oracle error = R* + slack, frozen error =
# R* + Delta*, extrapolated R* = R* + extrapolation error) are left out.
kt = {r["t"]: r for r in (json.loads(l) for l in open(f"{BASE}/kill_test_results.jsonl"))}
ka = {r["t"]: r for r in (json.loads(l) for l in open(f"{BASE}/kill_test_asym_results.jsonl"))}
kf = {r["t"]: r for r in (json.loads(l) for l in open(f"{BASE}/kill_test_fog_results.jsonl"))}
lines = [r"\begin{table}[!htbp]",
         r"\caption{Sanity checks against closed form. For each check, the Bayes risk $R^*(t)$, the slack of the retrained oracle, $\mathrm{Err}_{\text{oracle}}(t) - R^*(t)$, and the frozen classifier's true avoidable error $\Delta^*_{\text{frozen}}(t) = \mathrm{Err}_{\text{frozen}}(t) - R^*(t)$; where a generator is estimated at three low severities, the error of $R^*(t)$ extrapolated from it. Additive noise, equal priors: the hypothesis class (linear) contains the Bayes rule and the oracle is within $0.0043$ of $R^*$ throughout; the frozen classifier is Bayes-optimal by construction, so $\Delta^*_{\text{frozen}}$ is zero up to sampling noise. Unequal priors ($\pi_0 = 0.8$): the Bayes threshold moves with $t$, so a classifier frozen at $t \le 0.2$ has a known, nonzero $\Delta^*_{\text{frozen}}(t)$ (``predicted''), which the measured frozen error must match. It does, to within $0.0016$, and the oracle is within $0.0008$ of $R^*$. Fog: $R^*(t) \to 0.5$ as $t\to\infty$, so the corruption destroys information; the generator behind the extrapolation error is estimated from labelled class means and variances (the bracket of Section~\ref{sec:killtest} uses unlabelled samples), and the setting is symmetric, so the frozen side is not exercised. Negative values are finite-sample noise in the evaluation set.}",
         r"\centering\scriptsize\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\linewidth}{!}{",
         # extra space between the three groups of columns
         r"\begin{tabular}{r@{\hspace{8pt}}rrrr@{\hspace{10pt}}rrrr@{\hspace{10pt}}rrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{Additive noise, equal priors} & \multicolumn{4}{c}{Additive noise, unequal priors} & \multicolumn{4}{c}{Ornstein--Uhlenbeck fog} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
         r" & & & & extrap. & & & pred. & meas. & & & & extrap. \\",
         r"$t$ & $R^*$ & slack & $\Delta^*_{\text{frozen}}$ & err. & $R^*$ & slack & $\Delta^*_{\text{frozen}}$ & $-$pred. & $R^*$ & slack & $\Delta^*_{\text{frozen}}$ & err. \\",
         r"\midrule"]
for t in sorted(set(kt) | set(ka) | set(kf)):
    c = [f"{_hu(t, 1)}"]
    r = kt.get(t)
    c += [f"{_hu(r['r_star_closed'], 4)}", sg(r['oracle_slack']), sg(r['delta']), sg(r['extrapolation_error'])] if r else ["---"] * 4
    r = ka.get(t)
    c += [f"{_hu(r['r_star'], 4)}", sg(r['oracle_slack']), f"{_hu(r['delta_pred'], 4)}", sg(r['frozen_meas'] - r['frozen_pred'])] if r else ["---"] * 4
    r = kf.get(t)
    c += [f"{_hu(r['r_star_closed'], 4)}", sg(r['oracle_slack']), sg(r['delta']), sg(r['extrapolation_error'])] if r else ["---"] * 4
    lines.append(" & ".join(c) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\label{tab:app-killtest}", r"\end{table}"]
with open(f"{OUT}/killtest_table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("killtest_table.tex written")

# ---------------- CIFAR-10 full table: the main run (TENT and EATA with Adam) ----------------
# Oracle, frozen, BN-adapt, TENT and EATA all come from one run, which computes all of them
# from the same frozen model: oct3/adam-main for the blurs and fog, kaggle_tent_fixed for
# noise. An earlier version took BN-adapt from one run and TENT/EATA from a different one,
# which compared two different model instances and produced meaningless single-point claims
# such as "BN-adapt beats TENT". DANN has no oracle of its own, so it is paired with the
# same-seed oracle from this run -- not with the mean, which would hide the oracle's own
# seed-to-seed variance inside DANN's standard deviation.
import glob
bn_rows_by_seed = {1: [], 2: [], 3: []}
for p_ in sorted(glob.glob(f"{BASE}/oct3/adam-main-s[0-9]/output/cifar10_c_results_adam_main_seed*.jsonl")) + \
        [f"{BASE}/kaggle_tent_fixed_s{s_}/output/cifar10_c_results_tentfixed_seed{s_}.jsonl" for s_ in (1, 2, 3)]:
    for l in open(p_):
        r = json.loads(l)
        r["family"] = {"blurfft_s15_a01": "blur_heat"}.get(r["family"], r["family"])
        bn_rows_by_seed[r["seed"]].append(r)

dann_rows_by_seed = {}
for seed in [1, 2, 3]:
    dann_rows_by_seed[seed] = [json.loads(l) for l in open(f"{BASE}/kaggle_cifar10_c_dann/output_seed{seed}_v2fix/cifar10_c_results_dann_seed{seed}_v2fix.jsonl")]

# DANN blur_heat: seed 1 from the first run, seeds 2 and 3 added later. A missing seed
# is skipped, and the DANN column for that family then rests on fewer seeds.
bh_dann = {1: "kaggle_cifar10_c_dann_blurheat/output_seed1",
           2: "kaggle_dann_blurheat_s2/output_seed2",
           3: "kaggle_dann_blurheat_s3/output_seed3"}
dann_bh_seeds = []
for seed, d in bh_dann.items():
    p = f"{BASE}/{d}/cifar10_c_results_dann_blurheat_seed{seed}.jsonl"
    if os.path.exists(p):
        dann_rows_by_seed[seed] += [json.loads(l) for l in open(p)]
        dann_bh_seeds.append(seed)
    else:
        print(f"WARNING: DANN blur_heat seed{seed} missing ({p})")
print(f"DANN blur_heat seeds: {len(dann_bh_seeds)} {dann_bh_seeds}")

oracle_by_key_seed = defaultdict(dict)  # k -> {seed: oracle}
d_frozen = defaultdict(list)
d_bnadapt = defaultdict(list)
d_tent = defaultdict(list)
d_eata = defaultdict(list)
train_flag = {}
for seed, rs in bn_rows_by_seed.items():
    for r in rs:
        k = (r["family"], r["t"])
        oracle_by_key_seed[k][seed] = r["err_oracle"]
        d_frozen[k].append(r["delta_frozen"])
        d_bnadapt[k].append(r["delta_bnadapt"])
        d_tent[k].append(r["delta_tent"])
        d_eata[k].append(r["delta_eata"])
        train_flag[k] = r["is_train_severity"]

oracle_by_key = {k: list(v.values()) for k, v in oracle_by_key_seed.items()}  # for monotonicity/kill-test reuse below

d_dann = defaultdict(list)
for seed, rs in dann_rows_by_seed.items():
    for r in rs:
        k = (r["family"], r["t"])
        d_dann[k].append(r["err_dann"] - oracle_by_key_seed[k][seed])  # same-seed pairing



def ms(vals, sign=True):
    """mean $\\pm$ standard deviation in math mode, so a negative mean gets a real minus sign"""
    if not vals:
        return "---"
    m = st.mean(vals)
    s = st.stdev(vals) if len(vals) > 1 else 0.0
    return f"${_hu(m, 3, sign)}{{\\pm}}{_hu(s, 3)}$"


lines = [r"\begin{table}[!htbp]",
         r"\caption{CIFAR-10, the oracle error and every $\Delta_X(t)$ of the main run (measured avoidable error), mean $\pm$ standard deviation over three seeds; the other errors are in the result files of the archive, and differences quoted in the text use unrounded values; $\dagger$ marks the labelled training severities of the frozen model and DANN (each DANN model also sees unlabelled images at its target severity). TENT and EATA use Adam at $10^{-3}$, one step per batch (Section~\ref{sec:adaptation}); Table~\ref{tab:sgd-all} gives the SGD run. DANN comes from a separate run, paired with the same-seed oracle of the main run; oracles differ between runs by up to $0.065$, and Online Appendix~\ref{app:dann} compares DANN without the oracle. In the control the Bayes risk is flat at the severities used, so the oracle's rise there is slack (Section~\ref{sec:oracle}). At fog $t=4$ the oracle is at $0.84$, near chance ($0.9$).}",
         r"\centering\scriptsize\setlength{\tabcolsep}{2.5pt}",
         r"\resizebox{\linewidth}{!}{",
         r"\begin{tabular}{llrrrrrrl}", r"\toprule",
         r"Family & $t$ & $\mathrm{Err}_{\text{oracle}}$ & $\Delta_{\text{frozen}}$ & $\Delta_{\text{BN-adapt}}$ & $\Delta_{\text{TENT}}$ & $\Delta_{\text{EATA}}$ & $\Delta_{\text{DANN}}$ & \\", r"\midrule"]
# the family order and column order of Table 13 (noise, heat-equation blur, fog, control; DANN last)
_fam_order = {"gauss_noise": 0, "blur_heat": 1, "fog_beer_lambert": 2, "gauss_blur": 3}
for k in sorted(oracle_by_key.keys(), key=lambda kk: (_fam_order[kk[0]], kk[1])):
    fam, t = k
    dagger = r"$\dagger$" if train_flag[k] else ""
    lines.append(f"{fam_names[fam]} & {_hu(t, 3)} & {ms(oracle_by_key[k], False)} & {ms(d_frozen[k])} & {ms(d_bnadapt[k])} & {ms(d_tent[k])} & {ms(d_eata[k])} & {ms(d_dann[k])} & {dagger} \\\\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\label{tab:app-cifar}", r"\end{table}"]
with open(f"{OUT}/cifar_table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("cifar_table.tex written")

# ---------------- the SGD run: TENT and EATA at SGD (momentum 0.9, 1e-3) ----------------
bn_dirs = {1: "kaggle_cifar10_c_bnadapt/output_seed1", 2: "kaggle_cifar10_c_bnadapt/output_seed2", 3: "kaggle_cifar10_c_bnadapt_b/output_seed3"}
bh_dirs = {1: "kaggle_cifar10_c_bnadapt_blurheat/output_seed1", 2: "kaggle_cifar10_c_bnadapt_blurheat/output_seed2",
           3: "kaggle_blurheat_bnadapt_s3/output_seed3"}
SGD_RUN = {"gauss_noise": [], "blur_heat": [], "fog_beer_lambert": [], "gauss_blur": []}
for s_, d in bn_dirs.items():
    for l in open(f"{BASE}/{d}/cifar10_c_results_bnadapt_seed{s_}.jsonl"):
        r = json.loads(l)
        SGD_RUN[r["family"]].append(r)
for s_, d in bh_dirs.items():
    for l in open(f"{BASE}/{d}/cifar10_c_results_bnadapt_blurheat_seed{s_}.jsonl"):
        SGD_RUN["blur_heat"].append(json.loads(l))
lines = [r"\begin{table}[!htbp]",
         r"\caption{SGD run: TENT and EATA at SGD, momentum $0.9$, $10^{-3}$, one step per batch; oracle error and $\Delta_X(t)$, three seeds, mean $\pm$ standard deviation (differences quoted in the text use unrounded values); $\dagger$: training severities. Oracles, frozen models and BN-adapt were trained and evaluated as in the main run (Table~\ref{tab:app-cifar}), in a separate run.}",
         r"\centering\scriptsize\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{0.85}",
         r"\begin{tabular}{llrrrrrl}", r"\toprule",
         r"Family & $t$ & $\mathrm{Err}_{\text{oracle}}$ & $\Delta_{\text{frozen}}$ & $\Delta_{\text{BN-adapt}}$ & $\Delta_{\text{TENT}}$ & $\Delta_{\text{EATA}}$ & \\", r"\midrule"]
for fam in ("gauss_noise", "blur_heat", "fog_beer_lambert", "gauss_blur"):
    for t in sorted({r["t"] for r in SGD_RUN[fam]}):
        rs = [r for r in SGD_RUN[fam] if r["t"] == t]
        dagger = r"$\dagger$" if rs[0]["is_train_severity"] else ""
        cells = [ms([r[k] for r in rs], k != "err_oracle") for k in ("err_oracle", "delta_frozen", "delta_bnadapt", "delta_tent", "delta_eata")]
        lines.append(f"{fam_names[fam]} & {_hu(t, 3)} & " + " & ".join(cells) + f" & {dagger} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\label{tab:sgd-all}", r"\end{table}"]
with open(f"{OUT}/sgd_table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("sgd_table.tex written")

# ---------------- single-model blur pair: three recipes (21 and 27 October) ----------------
_facts = json.load(open(f"{BASE}/paper/facts.json"))
_BB = [_facts["blur_joint"], _facts["blur_joint_ps15"], _facts["blur_joint_full"]]


def _pair(a, b, nd=3):
    return f"{_hu(a, nd)} / {_hu(b, nd)}"


lines = [r"\begin{table}[!htbp]",
         r"\caption{Single-model blur pair at $t = 2$: one frozen model per seed, trained on clean images and on $t = 0.05$ and $0.1$ of both blurs (a fifth of the images each), three seeds; det.\ is deterministic blur and heat is heat-equation blur. $R$ is the error BN-adapt removes under deterministic blur over that under heat-equation blur. The rule, fixed before each run, calls the result replicating if $R > 1$ in every seed and $R \ge 2$ from seed means, weakening if only the first holds, and not replicating otherwise. $R$ does not involve the oracle. The last two ratios do: they are measured against oracles retrained at $t = 2$ with the run's own recipe, and inherit their slack. The first column is the 15-epoch rerun of Section~\ref{sec:cifar} (one crop offset and flip per batch); the other two use per-sample crops and flips.}",
         r"\label{tab:blur-budget}", r"\centering\scriptsize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lccc}", r"\toprule",
         r" & 15 epochs, per batch & 15 epochs, per sample & 200 epochs, per sample \\", r"\midrule",
         r"$R$ in seeds 1, 2, 3 & " + " & ".join(", ".join(_hu(x, 1) for x in b["ratio_per_seed"]) for b in _BB) + r" \\",
         r"$R$ from seed means & " + " & ".join(_hu(b["ratio_of_means"], 1) for b in _BB) + r" \\",
         r"Rule & " + " & ".join(b["outcome"] for b in _BB) + r" \\",
         r"\addlinespace",
         r"Frozen error, det.\ / heat & " + " & ".join(_pair(b["frozen_det"], b["frozen_heat"]) for b in _BB) + r" \\",
         r"Error BN-adapt removes, det.\ / heat & " + " & ".join(_pair(b["bn_removes_det"], b["bn_removes_heat"]) for b in _BB) + r" \\",
         r"Clean error (frozen error at $t = 0$) & " + " & ".join(_hu(b["clean"], 3) for b in _BB) + r" \\",
         r"\addlinespace",
         r"Oracle error, det.\ / heat & " + " & ".join(_pair(b["oracle_det"], b["oracle_heat"]) for b in _BB) + r" \\",
         r"Ratio of $\Delta_{\text{frozen}}$, det.\ over heat & " + " & ".join(_hu(b["gap_ratio"], 2) for b in _BB) + r" \\",
         r"Ratio of recovered fractions & " + " & ".join(_hu(b["recovered_ratio"], 2) for b in _BB) + r" \\",
         r"\bottomrule", r"\end{tabular}", r"\end{table}"]
with open(f"{OUT}/blur_budget_table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("blur_budget_table.tex written")

# ---------------- fog oracle against the noise oracle at equal Bayes risk (main run; was a hand table) ----------------
_eq = _facts["fog_noise_eq"]
lines = [r"\begin{table}[!htbp]",
         r"\caption{Fog oracle against the noise oracle at the equivalent severity $t_{\text{noise}} = v(t)/2$, where by Proposition~\ref{prop:equivalence} the Bayes risks are equal. Three-seed means of the main run; the noise oracle is interpolated between grid points. At $t=0$ the two tasks are identical, so that row measures run-to-run variation between the two families' oracles. Fog at $t=2$ and $t=4$ corresponds to $t_{\text{noise}} = " + _hu(_facts["fog_t2_tnoise"], 3) + "$ and $" + _hu(_facts["fog_t4_tnoise"], 1) + r"$, outside the noise grid.}",
         r"\label{tab:fog-noise}", r"\centering", r"\scriptsize", r"\begin{tabular}{ccccc}", r"\toprule",
         r"Fog $t$ & $t_{\text{noise}}$ & Fog oracle & Noise oracle & Difference \\", r"\midrule"]
for t in ("0.0", "0.1", "0.25", "0.5", "1.0"):
    e = _eq[t]
    lines.append(f"{float(t):.2f} & {_hu(e['t_noise'], 4)} & {_hu(e['fog_oracle'], 4)} & {_hu(e['noise_oracle'], 4)} & ${_hu(e['diff'], 4, True)}$ \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
with open(f"{OUT}/fog_noise_table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("fog_noise_table.tex written")

# ---------------- blur factorial: error removed by BN-adapt (3 October) ----------------
FBR = []
for pat in ("blur-factorial-s[0-9]/output/cifar10_c_results_factorial_seed*.jsonl",
            "blur-factorial-extra-s[0-9]/output/cifar10_c_results_factorial_extra_seed*.jsonl"):
    for p in sorted(glob.glob(f"{BASE}/oct3/{pat}")):
        FBR += [json.loads(l) for l in open(p)]
MAIN = {}   # the SGD run, from which the factorial's heat-equation cell was taken
for s_, d in {1: "kaggle_cifar10_c_bnadapt/output_seed1", 2: "kaggle_cifar10_c_bnadapt/output_seed2",
              3: "kaggle_cifar10_c_bnadapt_b/output_seed3"}.items():
    for l in open(f"{BASE}/{d}/cifar10_c_results_bnadapt_seed{s_}.jsonl"):
        r = json.loads(l)
        if r["family"] == "gauss_blur":
            MAIN.setdefault(("gauss_blur", r["t"]), []).append(r)
for s_, d in {1: "kaggle_cifar10_c_bnadapt_blurheat/output_seed1", 2: "kaggle_cifar10_c_bnadapt_blurheat/output_seed2",
              3: "kaggle_blurheat_bnadapt_s3/output_seed3"}.items():
    for l in open(f"{BASE}/{d}/cifar10_c_results_bnadapt_blurheat_seed{s_}.jsonl"):
        r = json.loads(l)
        MAIN.setdefault(("blur_heat", r["t"]), []).append(r)


def removed(rs):
    return ms([r["err_frozen"] - r["err_bnadapt"] for r in rs])


lines = [r"\begin{table}[t]",
         r"\caption{Error removed by BN-adapt, $\mathrm{Err}_{\text{frozen}} - \mathrm{Err}_{\text{BN-adapt}}$, at held-out severities, mean $\pm$ standard deviation over three seeds. The four right columns are a factorial on one periodic Fourier operator, with the noise term ($\sigma_{\text{blur}}$) and the contrast floor ($a_{\min}$) on or off; its last cell, heat-equation blur, is from the SGD run. The left column, the SGD run's deterministic blur, is not part of it. Only the noise term changes the Bayes risk.}",
         r"\label{tab:factorial}", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{cccccc}", r"\toprule",
         r" & Reflect-padded, & \multicolumn{4}{c}{Periodic Fourier operator} \\",
         r"\cmidrule(lr){3-6}",
         r"$t$ & sampled kernel & no noise, no floor & floor only & noise only & both (heat-eq.\ blur) \\", r"\midrule"]
for t in (0.25, 0.5, 1.0, 2.0):
    cells = [removed(MAIN[("gauss_blur", t)])] + \
            [removed([r for r in FBR if r["family"] == fam and r["t"] == t]) for fam in ("blurfft_s0_a0", "blurfft_s0_a01", "blurfft_s15_a0")] + \
            [removed(MAIN[("blur_heat", t)])]
    lines.append(f"{_hu(t, 2)} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
with open(f"{OUT}/factorial_table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("factorial_table.tex written")

# ---------------- fog pairs matched in equivalent variance (3 October) ----------------
def _rows(pat):
    out = []
    for p in sorted(glob.glob(f"{BASE}/oct3/{pat}")):
        out += [json.loads(l) for l in open(p)]
    return out


FCR = _rows("fog-common-s[0-9]/output/cifar10_c_results_fog_common_seed*.jsonl")
FJR = _rows("fog-joint-s[0-9]/output/cifar10_c_results_fog_joint_seed*.jsonl")


def _m(rows, fam, t, model, key="err_frozen"):
    xs = [r[key] for r in rows if r["family"] == fam and abs(r["t"] - t) < 1e-9 and r["model"] == model]
    return st.mean(xs)


drift_ts = sorted({r["t"] for r in FJR if r["family"] == "fog_drift"})
diff_ts = sorted({r["t"] for r in FJR if r["family"] == "fog_diffuse"})
lines = [r"\begin{table}[t]",
         r"\caption{Fog pairs matched in equivalent noise variance $v$, three-seed means. By Proposition~\ref{prop:equivalence} the two members of each pair have exactly the same Bayes risk. The $v$ ratio is $v$ as a multiple of the largest $v$ the models were trained on, the same for both members; the extrapolation horizon of Table~\ref{tab:ablation} is the corresponding ratio of severities. All models here are trained for 15 epochs. The joint model is one network trained on both regimes; the separate models are one per regime, trained over ranges matched in $v$; all have the same budget. A model trained on clean images only (not shown) is at chance, $0.89$ to $0.90$, at every point.}",
         r"\label{tab:matched}", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{cccccccccc}", r"\toprule",
         r" & \multicolumn{2}{c}{Severity $t$} & & \multicolumn{2}{c}{Oracle} & \multicolumn{2}{c}{Joint model} & \multicolumn{2}{c}{Separate models} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
         r"$v$ & Drift & Diffusion & $v$ ratio & Drift & Diffusion & Drift & Diffusion & Drift & Diffusion \\", r"\midrule"]
for td, tD in zip(drift_ts, diff_ts):
    v = [r["v"] for r in FJR if r["family"] == "fog_diffuse" and r["t"] == tD][0]
    hz = [r["v_horizon"] for r in FJR if r["family"] == "fog_diffuse" and r["t"] == tD][0]
    cells = [f"{_hu(v, 3)}", f"{_hu(td, 2)}", f"{_hu(tD, 0)}", f"{_hu(hz, 1)}",
             f"{_hu(_m(FCR, 'fog_drift', td, 'clean', 'err_oracle'), 3)}", f"{_hu(_m(FCR, 'fog_diffuse', tD, 'clean', 'err_oracle'), 3)}",
             f"{_hu(_m(FJR, 'fog_drift', td, 'joint'), 3)}", f"{_hu(_m(FJR, 'fog_diffuse', tD, 'joint'), 3)}",
             f"{_hu(_m(FCR, 'fog_drift', td, 'drift_matched'), 3)}", f"{_hu(_m(FCR, 'fog_diffuse', tD, 'diffuse_own'), 3)}"]
    lines.append(" & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
with open(f"{OUT}/matched_table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("matched_table.tex written")

# ---------------- scale: matched fog pairs on CIFAR-100 and Tiny-ImageNet ----------------
C1 = _rows("c100-fog-common-s[0-9]/output/cifar100_c_results_c100_fog_common_seed*.jsonl")
CJ = _rows("c100-fog-joint-s[0-9]/output/cifar100_c_results_c100_fog_joint_seed*.jsonl")
TF = _rows("tin-fog-common-s[0-9]/output/tin_results_tin_fog_common_seed*.jsonl")
lines = [r"\begin{table}[!htbp]",
         r"\caption{Fog pairs matched in equivalent noise variance $v$ on CIFAR-100 (three seeds) and Tiny-ImageNet (one seed); means. Models as in Table~\ref{tab:matched}, trained for 15 epochs; the Tiny-ImageNet run has no joint model and omits the pair at $v = 0.042$.}",
         r"\label{tab:scale}", r"\centering\scriptsize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lccccccc}", r"\toprule",
         r" & & \multicolumn{2}{c}{Oracle} & \multicolumn{2}{c}{Joint model} & \multicolumn{2}{c}{Separate models} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"Data set & $v$ & Drift & Diffusion & Drift & Diffusion & Drift & Diffusion \\", r"\midrule"]
for name, FC_, FJ_ in (("CIFAR-100", C1, CJ), ("Tiny-ImageNet", TF, None)):
    dts = sorted({r["t"] for r in FC_ if r["family"] == "fog_drift" and r["model"] == "drift_matched"
                  and any(abs(q["v"] - r["v"]) / r["v"] < 1e-3 for q in FC_ if q["family"] == "fog_diffuse")})
    for td in dts:
        v = [r["v"] for r in FC_ if r["family"] == "fog_drift" and r["t"] == td][0]
        tD = [r["t"] for r in FC_ if r["family"] == "fog_diffuse" and abs(r["v"] - v) / v < 1e-3][0]
        cells = [name, f"{_hu(v, 3)}", f"{_hu(_m(FC_, 'fog_drift', td, 'clean', 'err_oracle'), 3)}", f"{_hu(_m(FC_, 'fog_diffuse', tD, 'clean', 'err_oracle'), 3)}"]
        cells += [f"{_hu(_m(FJ_, 'fog_drift', td, 'joint'), 3)}", f"{_hu(_m(FJ_, 'fog_diffuse', tD, 'joint'), 3)}"] if FJ_ else ["---", "---"]
        cells += [f"{_hu(_m(FC_, 'fog_drift', td, 'drift_matched'), 3)}", f"{_hu(_m(FC_, 'fog_diffuse', tD, 'diffuse_own'), 3)}"]
        lines.append(" & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
with open(f"{OUT}/scale_table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("scale_table.tex written")

# ---------------- the joint model at 15 and at 200 epochs ----------------
def _jrows(pat):
    return [r for r in _rows(pat) if r["family"] != "clean"]


lines = [r"\begin{table}[t]",
         r"\caption{The joint model at the short budget used elsewhere in the paper (15 epochs, one crop and flip per batch) and at the standard CIFAR budget (200 epochs, per-sample crop and flip), at the fog pairs matched in equivalent variance $v$. Error on the drift and the diffusion member, three-seed means; the two members have the same Bayes risk. The clean row gives the joint model's clean test error, not a gap, measured only in the 200-epoch run and placed under its frozen errors; the joint model sees uncorrupted images in one fifth of its training data. Last two columns: the 200-epoch model's gap after BN-adapt and TENT (Adam).}",
         r"\label{tab:budget}", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{llcccccccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{15 epochs} & \multicolumn{5}{c}{200 epochs} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-10}",
         r"Data set & $v$ & Drift & Diffusion & Gap & Drift & Diffusion & Gap & BN-adapt & TENT \\", r"\midrule"]
for name, short, full in (("CIFAR-10", "fog-joint-s[0-9]/output/cifar10_c_results_fog_joint_seed*.jsonl",
                           "fog-joint-full-s[0-9]/output/cifar10_c_results_fog_joint_full_seed*.jsonl"),
                          ("CIFAR-100", "c100-fog-joint-s[0-9]/output/cifar100_c_results_c100_fog_joint_seed*.jsonl",
                           "c100-fog-joint-full-s[0-9]/output/cifar100_c_results_c100_fog_joint_full_seed*.jsonl")):
    S_, L_ = _jrows(short), _jrows(full)
    for td in sorted({r["t"] for r in S_ if r["family"] == "fog_drift"}):
        v = [r["v"] for r in S_ if r["family"] == "fog_drift" and r["t"] == td][0]
        tD = [r["t"] for r in S_ if r["family"] == "fog_diffuse" and abs(r["v"] - v) / v < 1e-3][0]
        cells = [name, f"{_hu(v, 3)}"]
        for R__ in (S_, L_):
            a, b = _m(R__, "fog_drift", td, "joint"), _m(R__, "fog_diffuse", tD, "joint")
            cells += [f"{_hu(a, 3)}", f"{_hu(b, 3)}", f"${_hu(a - b, 3, True)}$"]
        for key in ("err_bnadapt", "err_tent"):   # the 200-epoch model's gap after adaptation
            a = st.mean(r[key] for r in L_ if r["family"] == "fog_drift" and r["t"] == td)
            b = st.mean(r[key] for r in L_ if r["family"] == "fog_diffuse" and r["t"] == tD)
            cells.append(f"${_hu(a - b, 3, True)}$")
        lines.append(" & ".join(cells) + r" \\")
    cl_s = [r["err_frozen"] for r in _rows(short) if r["family"] == "clean"]
    cl_l = [r["err_frozen"] for r in _rows(full) if r["family"] == "clean"]
    # the clean error sits under the two frozen-error columns of its run, so it cannot be read as a gap
    lines.append(f"{name} & clean error & \\multicolumn{{2}}{{c}}{{{_hu(st.mean(cl_s), 3)}}} & & \\multicolumn{{2}}{{c}}{{{_hu(st.mean(cl_l), 3)}}} & & & \\\\"
                 if cl_s else f"{name} & clean error & \\multicolumn{{2}}{{c}}{{---}} & & \\multicolumn{{2}}{{c}}{{{_hu(st.mean(cl_l), 3)}}} & & & \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
with open(f"{OUT}/budget_table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("budget_table.tex written")

# ---------------- first-layer padding test: gaps of the 200-epoch joint model ----------------
_facts = json.load(open(f"{BASE}/paper/facts.json"))
if "pad_c10" in _facts and "pad_c100" in _facts:
    names = {"zeros": "zero (as trained)", "reflect": "reflect", "circular": "circular", "haze": "haze value",
             "standardize": "standardized at inference"}
    lines = [r"\begin{table}[!htbp]",
             r"\caption{The 200-epoch joint model in five inference variants, all on one fresh draw of the corruption noise, and retrained (``trained'') with reflect padding, GroupNorm, layer normalization or standardized input: gap (drift minus diffusion error at each matched fog pair), three-seed means; a star marks a pair passing the rule of Section~\ref{sec:fog-ablation}. The zero-padding rows differ slightly from Table~\ref{tab:budget} because of that draw.}",
             r"\label{tab:padding}",
             r"\centering\scriptsize\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{llcccccccc}", r"\toprule",
             r" & & \multicolumn{4}{c}{Frozen, at $v =$} & \multicolumn{4}{c}{BN-adapt, at $v =$} \\",
             r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}"]
    vs = sorted(_facts["pad_c10"]["zeros"]["frozen"], key=float)
    lines.append(r"Data set & Variant & " + " & ".join(f"${v}$" for v in vs + vs) + r" \\")
    lines.append(r"\midrule")
    for tag, ds in (("pad_c10", "CIFAR-10"), ("pad_c100", "CIFAR-100")):
        for k in ("zeros", "reflect", "circular", "haze", "standardize"):
            cells = []
            for key in ("frozen", "bnadapt"):
                for v in vs:
                    g = _facts[tag][k][key][v]
                    cells.append(f"${_hu(g['gap'], 3, True)}$" + (r"$^\ast$" if g["positive"] else ""))
            lines.append(f"{ds} & {names[k]} & " + " & ".join(cells) + r" \\")
        if tag == "pad_c10" and "fjr_pairs" in _facts:
            fr = sorted(_facts["fjr_pairs"], key=lambda q: q["v"])
            ad = sorted(_facts["fjr_adapt"], key=lambda q: q["v"])
            assert [f"{_hu(q['v'], 3)}" for q in fr] == vs
            cells = [f"${_hu(q['d_raw_mean'], 3, True)}$" + (r"$^\ast$" if q["positive"] else "") for q in fr]
            cells += [f"${_hu(q['bn_gap'], 3, True)}$" + (r"$^\ast$" if q["bn_positive"] else "") for q in ad]
            lines.append(r"CIFAR-10 & reflect, trained & " + " & ".join(cells) + r" \\")
            # the normalization ablation, retrained (no BN-adapt without batch normalization)
            for key, label in (("fjgn", "GroupNorm, trained"), ("fjln", "layer norm, trained"),
                               ("fjstd", "standardized, trained")):
                if key + "_pairs" not in _facts:
                    continue
                fr = sorted(_facts[key + "_pairs"], key=lambda q: q["v"])
                assert [f"{_hu(q['v'], 3)}" for q in fr] == vs
                cells = [f"${_hu(q['d_raw_mean'], 3, True)}$" + (r"$^\ast$" if q["positive"] else "") for q in fr]
                if key + "_adapt" in _facts:
                    ad = sorted(_facts[key + "_adapt"], key=lambda q: q["v"])
                    cells += [f"${_hu(q['bn_gap'], 3, True)}$" + (r"$^\ast$" if q["bn_positive"] else "") for q in ad]
                else:
                    cells += ["---"] * len(vs)
                lines.append(f"CIFAR-10 & {label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(f"{OUT}/padding_table.tex", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("padding_table.tex written")

# ---------------- CIFAR-10-C: first-layer padding with standard pretrained models ----------------
if "bench" in _facts:
    B = _facts["bench"]
    mnames = {"cifar10_resnet20": "ResNet-20", "cifar10_resnet56": "ResNet-56", "cifar10_vgg13_bn": "VGG-13-BN"}
    cnames = {"clean": "clean", "contrast": "contrast", "brightness": "brightness", "fog": "fog", "gaussian_noise": "Gaussian noise"}
    ms_ = _facts["bench_models"]
    _ses = [B[f"{m_}|{c_}|bnadapt"]["SE"] for m_ in ms_ for c_ in ("clean", "contrast", "brightness", "fog", "gaussian_noise")]
    # the caption's statement about the corrupted cells
    assert all(abs(B[f"{m_}|{c_}|bnadapt"]["G"]) > 3 * B[f"{m_}|{c_}|bnadapt"]["SE"]
               for m_ in ms_ for c_ in ("contrast", "brightness", "fog", "gaussian_noise"))
    short = {"cifar10_resnet20": "R-20", "cifar10_resnet56": "R-56", "cifar10_vgg13_bn": "VGG"}
    lines = [r"\begin{table}[!htbp]",
             r"\caption{CIFAR-10-C, pretrained ResNet-20 (R-20), ResNet-56 (R-56) and VGG-13-BN (VGG), first convolution padded with zeros (as trained) or reflect. Errors: five-severity means, zero padding; gain: zero-padding minus reflect-padding error. Paired standard errors of BN-adapt gains lie between " + f"{_hu(math.floor(min(_ses) * 1e4) / 1e4, 4)} and {_hu(math.ceil(max(_ses) * 1e4) / 1e4, 4)}" + r"; every BN-adapt gain under a corruption exceeds three times its standard error in magnitude.}",
             r"\label{tab:bench}",
             r"\centering\scriptsize\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{l" + "c" * (3 * len(ms_) + 1) + "}", r"\toprule",
             r" & \multicolumn{3}{c}{BN-adapt error} & \multicolumn{3}{c}{BN-adapt gain} & \multicolumn{3}{c}{Frozen gain} & TENT gain \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-11}",
             "Corruption & " + " & ".join([short[m_] for m_ in ms_] * 3) + f" & {short[ms_[0]]} " + r"\\", r"\midrule"]
    for c_ in ("clean", "contrast", "brightness", "fog", "gaussian_noise"):
        cells = [_hu(B[f'{m_}|{c_}|bnadapt']['err_zeros'], 4) for m_ in ms_]
        cells += [f"${_hu(B[f'{m_}|{c_}|bnadapt']['G'], 4, True)}$" for m_ in ms_]
        cells += [f"${_hu(B[f'{m_}|{c_}|frozen']['G'], 4, True)}$" if f"{m_}|{c_}|frozen" in B else "---" for m_ in ms_]
        te = B.get(f"{ms_[0]}|{c_}|tent")
        cells += [f"${_hu(te['G'], 4, True)}$" if te else "---"]
        lines.append(f"{cnames[c_]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(f"{OUT}/bench_table.tex", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("bench_table.tex written")

# ---------------- pretrained ImageNet classifiers on matched fog pairs (oct21) ----------------
_IMF, _IMR = _facts["imnet_first"], _facts["imnet_r2"]
_im_names = {"resnet50_v1": "ResNet-50 V1", "resnet50_v2": "ResNet-50 V2", "efficientnet_b0": "EfficientNet-B0",
             "vit_b_16": "ViT-B/16", "convnext_tiny": "ConvNeXt-T", "swin_t": "Swin-T"}


def _imcell(p, key="gap"):
    c = f"${_hu(p[key], 3, True)}$" + (r"$^\ast$" if key == "gap" and p["verified"] and p["informative"] else "")
    return c if p["informative"] else f"({c})"


_vs = [p["v"] for p in _IMF["resnet50_v1"]["pairs"]]


def _imrow(m_):
    """frozen row: clean error, the gaps, and over the informative pairs the smallest per-seed |gap| and largest floor"""
    return (f"{_im_names[m_]} & {_hu(_IMF[m_]['clean'], 3)} & " + " & ".join(_imcell(p) for p in _IMF[m_]["pairs"])
            + f" & {_hu(_facts['imnet_seed_min_abs_gap'][m_], 3)} & {_hu(_facts['imnet_floor_max_model'][m_], 3)}" + r" \\")


lines = [r"\begin{table}[!htbp]",
         r"\caption{Pretrained ImageNet classifiers (torchvision weights) on the matched fog pairs of Section~\ref{sec:fog-ablation}: gap (drift minus diffusion error), mean over three noise seeds of one fixed model on $10{,}000$ validation images (ten per class). All six use one preprocessing (short side $256$, centre crop $224$), and their clean errors are $" + _hu(min(_facts["imnet_clean_above_published"].values()), 3) + "$ to $" + _hu(max(_facts["imnet_clean_above_published"].values()), 3) + r"$ above the published ones. The models were never trained on fog. A star marks a gap verified by the rule of Section~\ref{sec:fog-ablation} with noise seeds in place of training seeds, so only against the variation of the noise draw; the floor is the gap between the two members mapped back by the known $L_t^{-1}$. Parentheses mark pairs the rule skips because they are not informative (a member above $0.95$ error or within $0.01$ of the clean error). The last two columns give, over a model's informative pairs, the smallest per-seed $|$gap$|$ and the largest per-seed floor; per-seed gaps and each pair's largest floor are in \texttt{oct21/summary.json} of the code archive, the errors on both members at $v = 0.042$ in Figure~\ref{fig:rank}, and every per-seed error in the result files. The rule is applied to frozen rows only, which come from the first runs (class-ordered batches, except Swin-T). The BN-adapt rows come from a rerun with shuffled batches, whose largest change of a frozen gap is $" + _hu(_facts["imnet_r2_max_gap_change"], 3) + r"$; they carry no stars, take their parentheses from that rerun's frozen errors, and give BN-adapt's clean error.}",
         r"\label{tab:imnet}", r"\centering\scriptsize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{lccccccccc}", r"\toprule",
         r" & Clean & \multicolumn{6}{c}{Gap at $v =$} & Min. & Max. \\", r"\cmidrule(lr){3-8}",
         r"Model & error & " + " & ".join(f"${v:.4f}$" if v < 0.005 else f"${v:.3f}$" for v in _vs) + r" & $|$gap$|$ & floor \\", r"\midrule",
         r"\multicolumn{10}{l}{\emph{Batch normalization, frozen}} \\"]
for m_ in ("resnet50_v1", "resnet50_v2", "efficientnet_b0"):
    lines.append(_imrow(m_))
lines.append(r"\multicolumn{10}{l}{\emph{Layer normalization, frozen}} \\")
for m_ in ("vit_b_16", "convnext_tiny", "swin_t"):
    lines.append(_imrow(m_))
lines.append(r"\multicolumn{10}{l}{\emph{Batch normalization, BN-adapt (rerun)}} \\")
for m_ in ("resnet50_v1", "resnet50_v2", "efficientnet_b0"):
    lines.append(f"{_im_names[m_]} & {_hu(_IMR[m_]['clean_bnadapt'], 3)} & " + " & ".join(_imcell(p, 'bn_gap') for p in _IMR[m_]["pairs"]) + r" & & \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
with open(f"{OUT}/imnet_table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("imnet_table.tex written")

# ---------------- summary stats used in the main text (printed for manual transcription) ----------------
print("\n--- summary numbers quoted in the main text ---")
for k in [("gauss_noise", 0.2), ("gauss_blur", 2.0), ("fog_beer_lambert", 2.0), ("fog_beer_lambert", 4.0)]:
    om = st.mean(oracle_by_key[k])
    print(f"{k}: oracle={_hu(om, 4)}  D_frozen={ms(d_frozen[k])}  D_bnadapt={ms(d_bnadapt[k])}  D_dann={ms(d_dann[k])}  D_tent={ms(d_tent[k])}  D_eata={ms(d_eata[k])}")

print("\n--- t=0 (clean) oracle error, per family ---")
for fam in fam_names:
    vals = [st.mean(oracle_by_key[(fam, 0.0)])]
    print(fam, oracle_by_key[(fam, 0.0)])

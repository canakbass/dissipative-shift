#!/usr/bin/env python3
"""Checks every number in main.tex against the raw results and the code.

Every numeric token in the paper, including the appendix tables pulled in with
\\input and numbers written as m x 10^e or 10^e, must fall into one class:

  claim      recomputed from the result files (via facts.json or directly) and
             compared after rounding to the digits shown, the paper's stated
             convention; a claim whose context no longer appears in the text fails
  table      a cell of a hand-written table, regenerated row by row from the data
  generated  a data row of a table produced by make_tables.py; the script is rerun
             into a temporary directory and its output must equal the committed file
  design     a setting of the experiments (learning rate, grid, prior, ...), read
             from the script that ran them and compared
  severity   a value written as "t = ..." (or t <= ..., t -> ...): it must be a
             severity that occurs in the result files
  formula    an integer coefficient inside a formula (the 2 in 2t, the 1 in 1 - e)
  noted      a historical value that no current file can reproduce, listed by hand
             with its reason

Captions and table headers are checked like any other text. The report lists
every token that falls in none of these classes, and the run fails if there is one.

Run from anywhere:  python paper/verify_claims.py      (exit code 1 on any failure)
Run paper/facts.py first if the result files have changed.
"""
import glob
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
TEX = open(os.environ.get("VERIFY_TEX", os.path.join(HERE, "main.tex"))).read()
FACTS = json.load(open(os.path.join(HERE, "facts.json")))


def _inline(text):
    return re.sub(r"\\input\{([^}]*)\}", lambda m: open(os.path.join(HERE, m.group(1))).read(), text)


BODY = _inline(TEX[TEX.find(r"\begin{document}"):])
# Online Appendices 1-3 (JMLR: papers above 35 pages review slowly) are checked with the paper they belong to
_OA_PATH = os.path.join(HERE, "online_appendix.tex")
if os.path.exists(_OA_PATH):
    _OAT = open(_OA_PATH).read()
    BODY += "\n" + _inline(_OAT[_OAT.find(r"\begin{document}"):])
BODY = re.sub(r"(?m)(?<!\\)%.*$", "", BODY)

FAILS, PASSES = [], 0
SPANS = []            # (start, end, class)


def F(*keys):
    v = FACTS
    for k in keys:
        v = v[str(k)] if isinstance(v, dict) else v[k]
    return v


def load(path):
    return [json.loads(l) for l in open(os.path.join(ROOT, path))]


def src(path):
    return open(os.path.join(ROOT, path)).read()


def const(path, pattern):
    """A constant read from a script: pattern has one capture group."""
    m = re.search(pattern, src(path), flags=re.M)
    if not m:
        FAILS.append(f"design source: /{pattern}/ not found in {path}")
        return float("nan")
    return float(eval(m.group(1), {"math": math}))


# --------------------------------------------------------------------------- patterns
NUM = r"(-?\d+(?:\{,\}\d{3})*(?:\.\d+)?(?:\\%)?)"


def P(template, marker=NUM):
    """A text template with '@' where each checked number stands. Everything else
    matches literally, with any run of whitespace matching any whitespace."""
    parts = template.split("@")
    esc = [re.sub(r"(?:\\\s)+|\s+", r"\\s+", re.escape(p)) for p in parts]
    return marker.join(esc)


def _decimals(s):
    s = s.replace("\\%", "").replace("{,}", "")
    return len(s.split(".")[1]) if "." in s else 0


def _num(s):
    return float(s.replace("\\%", "").replace("{,}", ""))


def _find(label, pattern):
    ms = list(re.finditer(pattern, BODY))
    if not ms:
        FAILS.append(f"{label}: context not found in text  /{pattern[:90]}/")
    return ms


HALF_TOL = 1e-4


def _round(value, d, rnd):
    """Rounding to d decimals: to nearest (halves away from zero), or in the direction that
    keeps a bound true (rnd="down" for lower bounds, "up" for upper bounds and tolerances)."""
    # the tolerance, a thousandth of the last digit, absorbs float32 storage noise in
    # the result files (errors are stored as float32, about 1e-8 off)
    if rnd == "down":
        return math.floor(value * 10 ** d + 1e-3) / 10 ** d
    if rnd == "up":
        return math.ceil(value * 10 ** d - 1e-3) / 10 ** d
    # to nearest, an exact half away from zero (Section 4.1). A half stored in float32, such
    # as 0.0145 -> 0.01449998, lies within 4e-5 of the last shown digit; the tolerance of
    # 1e-4 catches those and nothing else (42.54997, a ratio, is not a half)
    return math.copysign(math.floor(abs(value) * 10 ** d + 0.5 + HALF_TOL) / 10 ** d, value)


def _compare(label, txt, value, rnd=None):
    global PASSES
    want = _round(value, _decimals(txt), rnd)
    if math.isclose(_num(txt), want, abs_tol=1e-9):
        PASSES += 1
    else:
        FAILS.append(f"{label}: text says {txt}, source gives {value:.6g} (-> {want})")


def check(label, template, *values, cls="claim", rnd=None):
    """Each '@' in the template is a number compared with the matching value. rnd is
    None (nearest), "down" or "up" for every value, or a list with one entry per value."""
    rnds = rnd if isinstance(rnd, (list, tuple)) else [rnd] * len(values)
    for m in _find(label, P(template)):
        assert len(m.groups()) == len(values), label
        for i, (v, r) in enumerate(zip(values, rnds), 1):
            _compare(label, m.group(i), v, r)
            SPANS.append((*m.span(i), cls))


def design(label, template, *values):
    check(label, template, *values, cls="design")


SCI = r"(\d+(?:\.\d+)?)\\times\s*10\^\{(-?\d+)\}"


def check_sci(label, template, value, cls="claim", rnd=None):
    """'@' stands for m\\times10^{e}; the mantissa is compared at its shown digits."""
    global PASSES
    for m in _find(label, P(template, SCI)):
        mant, exp = m.group(1), int(m.group(2))
        want = _round(value / 10 ** exp, _decimals(mant), rnd)
        if math.isclose(float(mant), want, abs_tol=1e-9) and abs(math.log10(value) - exp) < 1.5:
            PASSES += 1
        else:
            FAILS.append(f"{label}: text says {mant}e{exp}, source gives {value:.4g}")
        SPANS.append((*m.span(0), cls))


POW = r"10\^\{(-?\d+)\}"


def check_pow(label, template, value, exact=True, cls="claim"):
    """'@' stands for a bare 10^{e}: equal to value (exact) or its order of magnitude."""
    global PASSES
    for m in _find(label, P(template, POW)):
        e = int(m.group(1))
        ok = math.isclose(value, 10.0 ** e, rel_tol=1e-9) if exact else round(math.log10(value)) == e
        if ok:
            PASSES += 1
        else:
            FAILS.append(f"{label}: text says 10^{e}, source gives {value:.3g}")
        SPANS.append((*m.span(0), cls))


def word(label, template, condition, cls="claim"):
    """A statement whose numbers (if any) are encoded in a condition computed from the
    data; the whole phrase is covered."""
    global PASSES
    for m in _find(label, P(template)):
        if condition:
            PASSES += 1
        else:
            FAILS.append(f"{label}: stated in the text but false in the data")
        SPANS.append((*m.span(0), cls))


def check_table(label, rows):
    """rows: expected row strings (cells joined with ' & '); each must appear inside
    the table carrying this label. Only the matched rows count as covered."""
    global PASSES
    at = BODY.find(f"\\label{{{label}}}")
    if at < 0:
        FAILS.append(f"table {label}: not found")
        return
    a = BODY.rfind(r"\begin{table}", 0, at)
    b = BODY.find(r"\end{table}", at)
    for r in rows:
        m = re.compile(P(r)).search(BODY, a, b)
        if m:
            PASSES += 1
            SPANS.append((*m.span(), "table"))
        else:
            FAILS.append(f"table {label}: expected row not found: {r}")


def noted(label, template, reason):
    for m in _find(label, P(template)):
        SPANS.append((*m.span(0), "noted"))
    NOTED.append((label, reason))


NOTED = []


def mean(xs):
    return sum(xs) / len(xs)


def _hu(x, nd, sign=False):
    """x rounded by the paper's rule (_round) and formatted, as in make_tables.py"""
    r = _round(x, nd, None)
    if r == 0:
        return f"{0.0:.{nd}f}"  # a rounded zero carries no sign
    return f"{r:+.{nd}f}" if sign else f"{r:.{nd}f}"


def pm(m, s):
    return f"${_hu(m, 3)} \\pm {_hu(s, 3)}$"


def ms(vals):
    m = sum(vals) / len(vals)
    s = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
    return pm(m, s)


abl = F("ablation")
W = F("wiener")
sw = F("sweep")
BN_SCRIPT = "kaggle_cifar10_c_bnadapt/cifar10_c_bnadapt_kaggle.py"
HEAT_SCRIPT = "kaggle_cifar10_c_bnadapt_blurheat/cifar10_c_bnadapt_blurheat_kaggle.py"
ABL_SCRIPT = "kaggle_fog_ablation/fog_ablation_kaggle.py"
KT_ASYM = json.load(open(os.path.join(ROOT, "kill_test_asym_threshold.json")))
KT_GEN = json.load(open(os.path.join(ROOT, "kill_test_fog_generator.json")))
HEATCOMP = json.load(open(os.path.join(ROOT, "test_heat_blur_results.json")))
KT = load("kill_test_results.jsonl")
KA = {r["t"]: r for r in load("kill_test_asym_results.jsonl")}
KF = load("kill_test_fog_results.jsonl")

# =========================================================================== abstract
SLACK_MAX = max(F("kt_noise_slack_max"), F("kt_fog_slack_max"), F("kt_asym_slack_max"))
prereg_rows = re.search(r"\\label\{tab:prereg\}.*?\\end\{table\}", BODY, re.S).group(0)
first = re.findall(r"\n(?:Wiener|Fog ablation|DANN|TENT)[^&]*&[^&]*&\s*([^&]*?)\s*&", prereg_rows)
# (review 28) the four main predictions counted from Table 6: two failed, one inconclusive then met, one held
_main4 = [o.split()[0].rstrip(":.") for o in first]
_count_ok = len(first) == 4 and _main4.count("Failed") == 2 and _main4.count("Held") == 1 and _main4.count("First") == 1
word("appendix prereg count", "of these four, two failed, one was not\nmet in a first test that we record as inconclusive and was met in its repeat, and one\nheld", _count_ok)
# (review 30) the introduction leaves the normalization direction open; Section 5.4 states where layer normalization acts
word("introduction: ImageNet layer normalization acts per token, untested", "The layer-normalized ImageNet\nmodels normalize each token or position across channels, unlike our CIFAR-10 layer normalization,\none group over all channels and pixels, which shrinks the gap there; why they show the larger gap was not tested",
     "acts per token (or position) across channels" in BODY and "Neither was tested." in BODY
     and re.search(r"^        return nn\.GroupNorm\(1, channels\)$", src("kaggle_oct3_runner/runner.py"), re.M) is not None)
# (review 30) the introduction no longer counts the outcomes ("introduction: prereg count" re-pointed); Appendix A does
word("introduction: prereg count", "that appendix reports every outcome, including the predictions that failed", _count_ok)
word("main predictions starred", "A star marks the prediction each document named as its main one",
     "Main prediction" in src("PREREG_v5_dann_lambda.md") and "Main prediction" in src("PREREG_v6_tent_hyperparams.md")
     and "If 1 and 2 both hold" in src("PREREG_v4_fog_ablation.md"), cls="design")
word("v3 predictions 2 and 3", "Narrowed to a composition check",
     "Prediction 2 was not pursued" in src("PREREG_v3.md") and "Prediction 3 was narrowed to a composition check" in src("PREREG_v3.md"), cls="design")
check("margin convention", "one-sided binomial margins at the $@\\%$ level", 5, cls="design")
word("margin convention level", "one-sided binomial margins at the $5\\%$ level", "_norm.ppf(0.95)" in src("paper/facts.py"), cls="design")
check("joint level", "so that it holds jointly with probability at least $@\\%$", 95, cls="design")
word("joint level is Bonferroni at 5%", "holds jointly with probability at least $95\\%$",
     "0.05 / 12" in src("paper/facts.py") and "0.05 / 6" in src("paper/facts.py"), cls="design")
word("mechanism rejected per prereg condition", "rejected, as the test document specified",
     "hypothesis is WRONG" in src("PREREG_v4_fog_ablation.md") and max(abl[k]["rec"] for k in abl if k.startswith("fog_drift") and "rec" in abl[k]) > 30, cls="design")
word("contribution: three seeds per condition", "On CIFAR-10 with three seeds, frozen-model error does not\nreveal",
     F("adam_main_seeds") == [1, 2, 3] and F("fjf_pairs")[0]["seeds"] == [1, 2, 3] and all(v["n"] == 3 for k, v in F("blur_factorial").items()))
# =========================================================================== first-layer padding (oct5)
_P10, _P100 = F("pad_c10"), F("pad_c100")
_pv = sorted(_P10["zeros"]["frozen"], key=float)
_outer2 = [k for k in _pv if _P10["reflect"]["frozen"][k]["positive"] and _P10["circular"]["frozen"][k]["positive"]]
_hz = max(_P10["zeros"]["frozen"][k]["gap"] for k in _outer2)
_hc = F("pad_c10_commuting_outer")
# the headline: the zero-padded (V0) and the reflect-trained (V1) joint models at the two outer pairs
_V0 = {f"{q['v']:.3f}": q for q in F("fjf_pairs")}
_V1 = {f"{q['v']:.3f}": q for q in F("fjr_pairs")}
_V1a = {f"{q['v']:.3f}": q for q in F("fjr_adapt")}
_hd = [_V[k]["d_raw_mean"] for _V in (_V0, _V1) for k in _outer2]
for lab, tpl in (("abstract", "without\nper-image standardization err $@$ to $@$ more at the most extrapolated pairs"),
                 ("contribution", "standardization (reflect or zero padding) err $@$ to $@$ more on the\nlower-contrast member at the two pairs farthest beyond their training range"),
                 ("conclusion", "standardization err\n$@$ to $@$ more on the lower-contrast member of the most extrapolated\nequal-information fog pairs")):
    check(f"headline range ({lab})", tpl, min(_hd), max(_hd))
word("abstract: the drift member is the lower-contrast one and errs more", "more on the lower-contrast member",
     all(F("matched_contrast")[k]["drift"] < F("matched_contrast")[k]["diffuse"] and _V[k]["d_raw_mean"] > 0 for _V in (_V0, _V1) for k in _outer2))
word("abstract: the lower-contrast member costs more error", "standardization err\n$0.07$ to $0.09$ more on the lower-contrast member",
     all(F("matched_contrast")[k]["drift"] < F("matched_contrast")[k]["diffuse"] and _V[k]["d_raw_mean"] > 0 for _V in (_V0, _V1) for k in _outer2))
word("headline: the two most extrapolated pairs, every seed", "farthest beyond their\ntraining range (the most extrapolated pairs; seed means, positive in each seed)",
     len(_outer2) == 2 and all(_V[k]["positive"] and min(_V[k]["d_raw"]) > 0 for _V in (_V0, _V1) for k in _outer2))
word("abstract: two padding models behind the headline", "On CIFAR-10, fog-trained 200-epoch batch-normalized ResNet-18 models without\nper-image standardization err",
     len(_hd) == 4 and set(_V0) >= set(_outer2) and set(_V1) >= set(_outer2))
_every_seed = len(_outer2) == 2 and all(_V[k]["positive"] and min(_V[k]["d_raw"]) > 0 for _V in (_V0, _V1) for k in _outer2)
# (review 29) the abstract's "(seed means, positive in each seed)" was cut for words; the caveat stays in the contributions
for _where, _tpl in (("contribution", "(the most extrapolated pairs; seed means, positive in each seed). With\nGroupNorm or layer normalization this gap"),):
    word(f"headline caveat in the {_where}: seed means, positive in each seed", _tpl, _every_seed)
_v1_bn_clean = not any(q["bn_positive"] for q in F("fjr_adapt"))
# claims withdrawn after the reflect-trained run and the normalization ablation: they must
# not come back in any wording. Matched case-insensitively on the text with math markers
# and line breaks removed.
# (review 27: the corrections log left the paper for CHANGELOG.md, so the whole paper is guarded)
assert r"\section{Corrections log}" not in BODY
_guarded = BODY
_flat = re.sub(r"\s+", " ", _guarded.replace("$", "").replace("\\%", "%").replace("~", " ")).lower()
_GAP = r"(?:gap|excess|difference|effect)"
WITHDRAWN = [
    # "a fifth (an eighth) of the gap comes from zero padding", in any order and spelling
    r"\b(?:a|an|one)[ -](?:fifth|eighth|quarter|third|tenth)\b[^.;]{0,80}\b(?:zero[ -]?padding|padding)",
    r"\b(?:zero[ -]?padding|padding)\b[^.;]{0,80}\b(?:a|an|one)[ -](?:fifth|eighth|quarter|third|tenth)\b",
    r"\b(?:21\.5|12\.8|21|22|20|13|12)\s*(?:%|per ?cent)[^.;]{0,80}\bpadding",
    r"\bpadding\b[^.;]{0,80}\b(?:21\.5|12\.8)\s*(?:%|per ?cent)",
    r"zero[ -]?padding (?:thus |therefore |alone )?(?:accounts|explains|causes|is responsible|contributes)",
    r"(?:part|some|share|fraction|portion|much|most) of (?:the |this |that )?(?:frozen )?" + _GAP
    + r"[^.;]{0,40}(?:comes|stems|arises|is due) (?:from|to) (?:the )?(?:first[ -](?:layer|convolution)'?s? )?zero",
    r"(?:part|some|share|fraction|portion|much|most) of (?:this|that|it) (?:comes|stems|arises|is due) (?:from|to)[^.;]{0,40}zero[ -]?padding",
    # "adaptation (test-time normalization, BN-adapt, TENT) does not close / remove the gap"
    r"(?:adaptation|test[ -]time normali[sz]ation|bn-adapt|tent|re-?estimat\w* (?:the )?(?:batch[ -])?statistics)"
    r"[^.;]{0,40}(?:does not|doesn't|cannot|can't|fails to|did not|do not) (?:close|remove|eliminate)",
    r"(?:not|never) closed? by (?:test[ -]time )?(?:adaptation|normali[sz]ation)",
    # an unqualified "the gap does not depend on normalization"
    r"" + _GAP + r" (?:does not|doesn't) depend on (?:the )?(?:batch[ -])?normali[sz]ation",
    # (review 28) a model ranking cannot reflect information: the models share one Bayes risk on each member
    r"(?:at least one|one) of (?:the )?(?:two )?rankings[^.;]{0,60}(?:information|bayes risk)",
    r"rankings?[^.;]{0,40}reflects? (?:the )?information",
]
for _old in WITHDRAWN:
    m_ = re.search(_old, _flat)
    if m_:
        FAILS.append(f"withdrawn claim back in the text: '{_flat[max(0, m_.start() - 30):m_.end() + 30]}'")
    else:
        PASSES += 1
word("V1: full gap (condition)", "Retrained with reflect padding, the model still errs more on\nthe drift member at these pairs",
     all(_V1[k]["positive"] for k in _outer2) and mean([_V1[k]["d_raw_mean"] for k in _outer2]) > 0.9 * mean([_V0[k]["d_raw_mean"] for k in _outer2])
     and min(_V1[k]["d_raw_mean"] for k in _outer2) > max(F("pad_c10_commuting_outer")))
# the normalization ablation (V2 GroupNorm 32, V3 layer norm, V4 standardized input), retrained
_N = {k: {f"{q['v']:.3f}": q for q in F(k + "_pairs")} for k in ("fjgn", "fjln", "fjstd")}
_outer3 = [k for k in _V1 if float(k) > 0.05]
_npos = {k: sum(_N[k][v]["positive"] for v in _outer3) for k in _N}
_norm_max = max(abs(q["d_raw_mean"]) for k in _N for q in _N[k].values())
check("inference padding lowers the gap", "changing the padding\nonly at inference gives $@$ to $@$", *F("pad_c10_commuting_outer"))
check("normalization: outer gaps", "the gaps at the outer pairs stay below $@$ in seed means (of mixed sign across\nseeds at four of the six)",
      max(abs(_N[k][v]["d_raw_mean"]) for k in ("fjgn", "fjln") for v in _outer3), rnd="up")
_mixed = [min(_N[k][v]["d_raw"]) < 0 < max(_N[k][v]["d_raw"]) for k in ("fjgn", "fjln") for v in _outer3]
word("normalization: outer gaps of mixed sign at four of six", "(of mixed sign across\nseeds at four of the six)",
     sum(_mixed) == 4 and len(_mixed) == 6)
word("normalization: none and one", "GroupNorm passed at no outer pair and layer normalization at one", (_npos["fjgn"], _npos["fjln"]) == (0, 1))
_ratio = [_V0[k]["d_raw_mean"] / _N[n_][k]["d_raw_mean"] for n_ in ("fjgn", "fjln") for k in _outer2]
# the GroupNorm and layer-normalization models are the zero-padded joint model with its normalization replaced
# "about fivefold": the four ratios of seed means (4.3 to 5.6) all lie in [4, 6]; their denominators are noisy
check("normalization: how much smaller", "$@$ to\n$@$ times smaller than for the zero-padded batch-normalization model at the most\nextrapolated pairs (Tables~\\ref{tab:budget} and~\\ref{tab:padding})", min(_ratio), max(_ratio))
word("normalization: three seeds each", "(three seeds each, otherwise as the joint model)",
     all(F(n_ + "_pairs")[0]["seeds"] == [1, 2, 3] for n_ in ("fjgn", "fjln", "fjstd")), cls="design")
check("normalization: clean errors", "at a cost in clean error\n($@$ and $@$)", F("fjgn_clean_err")[0], F("fjln_clean_err")[0])
check("standardized: clean error", "that it also costs no clean error ($@$,\nagainst $@$) is an empirical finding", F("fjstd_clean_err")[0], F("fjf_clean_err")[0])
# the standardized-input model was trained with zero padding, and per-image standardization at inference also
# leaves no pair passing with every padding, so the no-gap result does not depend on the padding
word("abstract: the scope excludes per-image standardization", "models without per-image standardization err",
     _npos["fjstd"] == 0 and all(abs(q["d_raw_mean"]) < 0.01 for q in _N["fjstd"].values()))
word("standardized: with any padding", "With any padding, a model trained on images standardized one by one",
     _npos["fjstd"] == 0 and not any(p for key in ("frozen", "bnadapt") for p in [q["positive"] for q in _P10["standardize"][key].values()]))
word("standardized: no gap, no cost", "sees identically\ndistributed members and has no gap",
     _npos["fjstd"] == 0 and all(abs(q["d_raw_mean"]) < 0.01 for q in _N["fjstd"].values())
     and not any(q["bn_positive"] for q in F("fjstd_adapt")) and F("fjstd_clean_err")[0] <= F("fjf_clean_err")[0])
# the abstract no longer mentions per-image standardization (review 18, C1 rule vi); it stays in the body
check("checks: BN-adapt closes", "absorb scale\nand offset and close the gap (to within $@$ with the padding\nchanged at inference, $@$ when trained with it, Table~\\ref{tab:padding})",
      max(F("pad_c10_bn_commuting_max"), F("pad_c100_bn_commuting_max")), max(abs(q["bn_gap"]) for q in F("fjr_adapt")), rnd="up")
word("checks: BN-adapt closes (condition)", "and close the gap (to within", _v1_bn_clean
     and not any(_P[k]["bnadapt"][q]["positive"] for _P in (_P10, _P100) for k in ("reflect", "circular", "haze") for q in _pv))
check("V1: keeps the gap", "at these pairs, by $@$ and $@$, the main numbers by a reporting rule", *[_V1[k]["d_raw_mean"] for k in _outer2])
word("rules: V1 is the main number", "Frozen: $2$ of $3$ outer pairs pass, so the gap is not a zero-padding artifact; BN-adapt: no pair passes; main numbers moved here, as fixed in advance",
     "the paper's main number moves to V1's difference" in src("rules/2026-10-05_retraining_and_normalization.md").replace("\n", " "))
word("V1 is the main number, as the rule fixed", "the main numbers by a reporting rule\nfixed before the run (Table~\\ref{tab:rules}), with the zero-padded values beside them",
     "the paper's main number moves to V1's difference" in src("rules/2026-10-05_retraining_and_normalization.md").replace("\n", " ") and _every_seed)
_ps_max = max(abs(_N[n_][v]["d_raw_mean"]) for n_ in ("fjgn", "fjln") for v in _outer3)
check("abstract: GN/LN below 0.02", "most extrapolated pairs,\nunder $@$ with GroupNorm or layer normalization", _ps_max, rnd="up")
check("contribution: GroupNorm/layer norm keep the gap below", "or layer normalization this gap stays below $@$ in seed means", _ps_max, rnd="up")
word("contribution: the outcome was mixed", "our pre-specified rule calls\nthe result mixed because with layer normalization one pair beyond the training range still passes", (_npos["fjgn"], _npos["fjln"]) == (0, 1))
# the discussion's restatements of the 7.7, 2.1 and 0.07-0.09 results were cut for space (review 17)
# "about fivefold" left the discussion (review 18): the ratio depends on which BN model is the base
check("discussion: CIFAR-10-C cells", "help BN-adapt ($@$ of $@$ cells; Appendix", F("bench_cells_helped"), F("bench_cells_helped") + F("bench_cells_hurt"))
word("discussion: the artifact did not appear on CIFAR-10-C", "On CIFAR-10-C,\nreflect padding did not help BN-adapt", set(F("bench_verdict").values()) == {"rejected"})
word("most depends on BN, does not need zero padding", "Replacing batch normalization shrinks most of the gap, and retraining with reflect\npadding does not",
     sum(_V1[k]["positive"] for k in _outer3) >= 2 and _npos["fjgn"] <= 1 and _npos["fjln"] <= 1
     and mean([_V1[k]["d_raw_mean"] for k in _outer2]) > 0.9 * mean([_V0[k]["d_raw_mean"] for k in _outer2]))
word("narrowed after the mixed outcome", "calls the outcome mixed (Table~\\ref{tab:rules}), and after seeing it we narrowed the main claim to models\nwith batch normalization and no per-image standardization", (_npos["fjgn"], _npos["fjln"]) == (0, 1))
word("the rule's branches as in the analysis script", "The rule: specific to batch normalization if neither variant passed at any outer pair, not specific if both passed at two or more, and mixed otherwise",
     "n2 >= 2 and n3 >= 2" in src("oct10/analyze_variants.py") and "n2 == 0 and n3 == 0" in src("oct10/analyze_variants.py"), cls="design")
check("V1 within run-to-run of V0", "within $@$ of the zero-padded model's", max(abs(_V1[k]["d_raw_mean"] - _V0[k]["d_raw_mean"]) for k in _outer2), rnd="up")
_V1V0 = max(abs(_V1[k]["d_raw_mean"] - _V0[k]["d_raw_mean"]) for k in _outer2)
_V1V0_cmp = all(abs(_V1[k]["d_raw_mean"] - _V0[k]["d_raw_mean"]) < max(_V0[k]["d_raw_sd"], _V1[k]["d_raw_sd"]) for k in _outer2)
_sds = [_V[k]["d_raw_sd"] for _V in (_V0, _V1) for k in _outer2]
check("V0/V1 seed-to-seed sd", "seed-to-seed standard deviations, $@$ to $@$, whereas", min(_sds), max(_sds))
word("V1-V0 difference comparable to the seed spread", "comparable to the\nseed-to-seed standard deviations",
     all(abs(_V1[k]["d_raw_mean"] - _V0[k]["d_raw_mean"]) < max(_V0[k]["d_raw_sd"], _V1[k]["d_raw_sd"]) for k in _outer2))
_dd = max(abs(_N[n_][k]["err_diffuse"] - _V0[k]["err_diffuse"]) for n_ in ("fjgn", "fjln") for k in _outer2)
check("not a compression near chance", "the drift member's error falls from $@$ and $@$\nto $@$ and $@$ with GroupNorm and to $@$ and $@$ with layer\nnormalization, while the diffusion member's moves by at most $@$",
      *[_V0[k]["err_drift"] for k in _outer2], *[_N["fjgn"][k]["err_drift"] for k in _outer2], *[_N["fjln"][k]["err_drift"] for k in _outer2], _dd,
      rnd=[None] * 6 + ["up"])
word("not a compression (condition)", "For GroupNorm and layer normalization this is not a compression near chance",
     all(_N[n_][k]["err_drift"] < _V0[k]["err_drift"] - 0.05 for n_ in ("fjgn", "fjln") for k in _outer2) and _dd < 0.02)
word("retrained models on CIFAR-10 only", "retrained padding and normalization variants are CIFAR-10",
     not glob.glob(os.path.join(ROOT, "oct3", "c100-fog-joint-full-*-s*")))
_gn = r"^        return nn\.GroupNorm\(32, channels\)$"
for tpl in ("\\citep{wu2018group} ($@$ groups) or\nlayer normalization", "GroupNorm has $@$ groups and\nlayer normalization one"):
    design(f"GroupNorm groups: {tpl[:25]}", tpl, 32 if re.search(_gn, src("kaggle_oct3_runner/runner.py"), re.M) else -1)
word("layer norm is one group", "layer normalization one",
     re.search(r"^        return nn\.GroupNorm\(1, channels\)$", src("kaggle_oct3_runner/runner.py"), re.M) is not None, cls="design")
check("rules: normalization counts", "outer pairs passing $@$ of $@$ with GroupNorm, $@$ of $@$ with layer normalization",
      _npos["fjgn"], len(_outer3), _npos["fjln"], len(_outer3))
word("rules: standardized no gap", "per-image standardization leaves no gap", _npos["fjstd"] == 0)
check("rules: V1 counts", "Frozen: $@$ of $@$ outer pairs pass, so the gap is not a zero-padding artifact",
      sum(_V1[k]["positive"] for k in _V1 if float(k) > 0.05), sum(1 for k in _V1 if float(k) > 0.05))
word("rules: V1 BN-adapt", "a zero-padding artifact; BN-adapt: no pair passes", _v1_bn_clean)
_mcf = F("matched_contrast")
check("border mismatch growth", "at the outer\npairs $@$ to $@$ for drift and $@$ to $@$ for diffusion members.",
      *[(1 - _mcf[k]["drift"]) / _mcf[k]["drift"] for k in ("0.089", "0.490")], *[(1 - _mcf[k]["diffuse"]) / _mcf[k]["diffuse"] for k in ("0.089", "0.490")])
_v089 = [k for k in _pv if k not in _outer2 and float(k) > 0.05][0]
check("rules: padding counts", "with reflect and with circular padding $@$ of $@$ outer pairs pass on CIFAR-10 and $@$ of $@$ on CIFAR-100",
      min(F("pad_c10_outer_positive")["reflect"], F("pad_c10_outer_positive")["circular"]), 3,
      min(F("pad_c100_outer_positive")["reflect"], F("pad_c100_outer_positive")["circular"]), 3)
_bn_clean = not any(_P[k]["bnadapt"][q]["positive"] for _P in (_P10, _P100) for k in ("reflect", "circular", "haze") for q in _pv)
word("appendix: BN-adapt gap disappears", "with every commuting padding the gap disappears at\nevery pair on both data sets", _bn_clean)
check("appendix: the padding decides BN-adapt's gap", "The zero padding the models were\ntrained with leaves a gap of $@$ to $@$ on CIFAR-10 and $@$ to $@$ on\nCIFAR-100",
      min(r["bn_gap"] for r in F("fjf_adapt")), max(r["bn_gap"] for r in F("fjf_adapt")),
      min(r["bn_gap"] for r in F("fjf100_adapt")), max(r["bn_gap"] for r in F("fjf100_adapt")))
word("appendix: frozen gap persists", "In the frozen model, by contrast, it persists at the two most extrapolated pairs of\nCIFAR-10 and the three outer pairs of CIFAR-100",
     len(_outer2) == 2 and F("pad_c100_outer_positive")["reflect"] == 3 == F("pad_c100_outer_positive")["circular"])
_reeval = {"frozen": [], "bnadapt": []}
for _tag, _key in (("pad_c10", "fjf"), ("pad_c100", "fjf100")):
    _st = {f"{q['v']:.3f}": q for q in F(_key + "_pairs")}
    _sa = {f"{q['v']:.3f}": q for q in F(_key + "_adapt")}
    for v_, g_ in F(_tag)["zeros"]["frozen"].items():
        _reeval["frozen"].append(abs(g_["gap"] - _st[v_]["d_raw_mean"]))
    for v_, g_ in F(_tag)["zeros"]["bnadapt"].items():
        _reeval["bnadapt"].append(abs(g_["gap"] - _sa[v_]["bn_gap"]))
check("appendix: re-evaluation tolerance", "by at most\n$@$ frozen and $@$ with BN-adapt", max(_reeval["frozen"]), max(_reeval["bnadapt"]), rnd="up")
design("appendix: pre-specified tolerance", "the pre-specified check allowed $@$ per\nseed", 0.04 if "<= 0.04" in src("oct5/analyze_padding.py") else -1)
word("appendix: trained rows, three seeds", "separate models, three seeds each, trained like\nthe joint model (200 epochs)",
     all(F(n_ + "_pairs")[0]["seeds"] == [1, 2, 3] for n_ in ("fjr", "fjgn", "fjln", "fjstd")) and re.search(
         r'^FULL_BUDGET = JOB in \("fog_joint_full", "c100_fog_joint_full", "fog_joint_full_reflect"\) \+ NORM_ABLATION_JOBS$',
         src("kaggle_oct3_runner/runner.py"), re.M) is not None, cls="design")
check("appendix: V1 clean error", "the reflect-padded one has clean error $@$", F("fjr_clean_err")[0])
check("padding table header", "Data set & Variant & $@$ & $@$ & $@$ & $@$ & $@$ & $@$ & $@$ & $@$", *[float(k) for k in _pv + _pv])

# --- CIFAR-10-C padding with pretrained models
_B, _BM = F("bench"), F("bench_models")
_bh = [_B[f"{m_}|{c_}|bnadapt"] for m_ in _BM for c_ in ("contrast", "brightness", "fog")]
_n_up, _n_down = sum(x["G"] > 0 for x in _bh), sum(x["G"] < 0 for x in _bh)
_bse = [_B[f"{m_}|{c_}|bnadapt"]["SE"] for m_ in _BM for c_ in ("clean", "contrast", "brightness", "fog", "gaussian_noise")]
check("bench caption: SE range", "gains lie between @ and @", min(_bse), max(_bse), rnd=["down", "up"])
word("bench caption: every corrupted gain beyond 3 SE", "every BN-adapt gain under a corruption exceeds three times its standard error",
     all(abs(_B[f"{m_}|{c_}|bnadapt"]["G"]) > 3 * _B[f"{m_}|{c_}|bnadapt"]["SE"] for m_ in _BM for c_ in ("contrast", "brightness", "fog", "gaussian_noise")))
word("bench: three models", "Three standard pretrained CIFAR-10 models", len(_BM) == 3, cls="design")
# (review 19) the Section 5.4 pointer to CIFAR-10-C repeated the discussion and was cut
# (review 19) the Section 5.4 pointer to CIFAR-10-C repeated the discussion and was cut
check("appendix F.1: padding residual", "leaves a gap of up to $@$ after BN-adapt and TENT", max(max(r["bn_gap"], r["tent_gap"]) for r in F("fjf_adapt")), rnd="up")
design("discussion: haze point", "haze\npoint ($A = @$) is far from it", const(BN_SCRIPT, r"^        A = ([\d.]+)$"))
# the discussion paragraph with the cell counts and the clean-image cost moved to Appendix F.1 (review 17);
# the counts stay in Table 7 (below) and the clean-image cost in Table 12
word("bench: cell counts agree in sign and at 3 SE", "BN-adapt better in $1$ of $9$ cells, worse in $8$",
     (_n_up, _n_down) == (F("bench_cells_helped"), F("bench_cells_hurt")) and F("bench_cells_helped") + F("bench_cells_hurt") == len(_bh))
check("bench: rules row", "fog): BN-adapt better in $@$ of $@$ cells, worse in $@$",
      F("bench_cells_helped"), len(_bh), F("bench_cells_hurt"))
word("bench: rejected for all three", "Rejected (contrast, brightness, fog)", set(F("bench_verdict").values()) == {"rejected"})
word("bench: hypothesis rejected (appendix)", "It is rejected for contrast, brightness and\nfog (Table~\\ref{tab:bench})", set(F("bench_verdict").values()) == {"rejected"})
_ab = src("bench/analyze_bench.py")
word("bench: rule as in the analysis script", "supported for a corruption\nif the gain is positive for all three models and above three standard errors for two,\nand rejected if it is at most one standard error for two",
     'all(x["G"] > 0 for x in s) and sum(x["G"] > 3 * x["SE"] for x in s) >= 2' in _ab and 'sum(x["G"] <= x["SE"] for x in s) >= 2' in _ab, cls="design")
_vc = _B["cifar10_vgg13_bn|contrast|bnadapt"]
word("bench: only VGG-13-BN contrast helps", "the\none gain, for VGG-13-BN under contrast",
     [k for k, x in _B.items() if k.endswith("|bnadapt") and "|clean|" not in k and x["G"] > 0] == ["cifar10_vgg13_bn|contrast|bnadapt"])
word("bench: almost all from severity 5", "almost entirely from the most severe level", _vc["per_severity"][4] / 5 > 0.9 * _vc["G"])
word("bench: contrast and brightness deterministic", "contrast\nand brightness are deterministic",
     "np.random" not in src("bench/make_cifar10c_subset.py").split("def contrast")[1].split("def main")[0], cls="design")
# =========================================================================== introduction
check("contribution asym", "matches the analytical\nprediction within $@$ at all severities", F("kt_asym_predmiss_max"), rnd="up")
check("contribution: oracle tracks R*", "the oracle tracks $R^*(t)$ within $@$", SLACK_MAX, rnd="up")

# =========================================================================== theory
he = F("heat_eq_cov")
check("partial order range", "on CIFAR-10 these are $@$ and $@$", he["0.25"]["min"], he["0.25"]["max"])
check("partial order noise", "additive noise with variance $@$, and no severity", he["0.25"]["min"])
grid_v_max = max([2 * t for t in (0.2,)] + [2 * F("fog_t4_tnoise")] + [r["v_eq"] for r in abl.values()])
check("partial order: the largest modal variance again", "or fog grids reaches $@$", he["0.25"]["max"])
word("partial order: nothing on our grids above it", "no severity on our noise\nor fog grids reaches",
     grid_v_max < he["0.25"]["max"])
design("CIFAR fog params", "Fog becomes severe quickly: with $a = @$ and\n$\\sigma_{\\text{fog}} = @$",
       1.0 if "decay = np.exp(-t)" in src(BN_SCRIPT) else -1, const(BN_SCRIPT, r"^FOG_SIGMA = ([\d.]+)"))
check("fog t=1 -> t_noise", "corresponds to $t_{\\text{noise}} = @$,\n$t = 2$ to $@$", F("fog_t1_tnoise"), F("fog_t2_tnoise"))
check("fog t=4 -> t_noise", "and $t = 4$ to $@$, while our noise grid stops at $@$", F("fog_t4_tnoise"), F("noise_grid_max"))
ablp = {k: (const(ABL_SCRIPT, rf'"{k}": dict\(a=([\d.]+)'), const(ABL_SCRIPT, rf'"{k}": dict\(a=[\d.]+, sigma=([\d.]+)')) for k in ("fog_drift", "fog_diffuse")}
word("four times the scattering", "four times the scattering coefficient",
     math.isclose(ablp["fog_diffuse"][1] / ablp["fog_drift"][1], 4.0))
design("ablation sigmas (theory)", "regimes\n($\\sigma_{\\text{fog}} = @$ and $\\sigma_{\\text{fog}} = @$) reach",
       ablp["fog_drift"][1], ablp["fog_diffuse"][1])
check("ablation end v (theory)", ") reach $@$ and\n$@$ (Online Appendix",
      abl["fog_drift@3.0"]["v_eq"], abl["fog_diffuse@8.0"]["v_eq"])

# =========================================================================== scope
HEAT_SIG = 15.0 if "15.0**2" in src(HEAT_SCRIPT) else -1
HEAT_AMIN = 0.1 if "+ 0.1  # BLUR_HEAT_A_MIN" in src(HEAT_SCRIPT) else -1
design("heat params", "On $@\\times@$ images we set $\\sigma_{\\text{blur}} = @$ and $a_{\\min} = @$", 32, 32, HEAT_SIG, HEAT_AMIN)
check("heat noise DC and max", "at $t = 2$ its variance is $@$ at the DC component\n($\\omega^2 = @$) and $@$ at the Nyquist corner ($\\omega^2 = @$)",
      F("heat_noisevar_t2_dc_unitary"), HEAT_AMIN, F("heat_noisevar_t2_max_unitary"), F("heat_omega2_max"))
check("heat DC attenuation", "attenuates even the DC mode, by a factor of\n$@$ at $t = 2$", F("heat_dc_decay_t2"))
design("deterministic blur truncation", "sampled and truncated at $@$ standard deviations",
       inspect.signature(__import__("scipy.ndimage", fromlist=["gaussian_filter"]).gaussian_filter).parameters["truncate"].default
       if "truncate" not in re.search(r"gaussian_filter\(imgs[^)]*\)", src(BN_SCRIPT)).group(0) else -1)
design("operator size", "As a\nlinear map on $@\\times@$ images", 32, 32)
design("control grid size", "Deterministic Gaussian blur on\n$@\\times@$ images is injective", 32, 32)
word("pixel range [0,1]", "We do not clip pixel intensities to\n$[0,1]$", "/ 255.0" in src(BN_SCRIPT), cls="design")
op = F("blur_operator")
check_sci("blur min sv t=0.25", "smallest singular value is $@$ at\n$t = 0.25$", op["0.25"]["min_sv_2d"])
check_sci("blur min sv t=2", "and $@$ at $t = 2$. It is nonzero at every severity we use", op["2.0"]["min_sv_2d"])
# two fog estimators: the bracket of Theorem 4 uses unlabelled samples, the extrapolation error of Table 8 class means
word("bracket estimated without labels", "estimated without labels\nat three low severities",
     "estimated from unlabelled samples" in src("certified_extrapolation.py"), cls="design")
word("extrapolation-error estimator uses labels", "with labels, from $20{,}000$ samples per low severity",
     "def estimate_generator" in src("kill_test_fog.py") and "class means are estimated from samples" in src("kill_test_fog.py"), cls="design")
word("control injective at the severities used (5.3)", "is injective at every severity we use (Section~\\ref{sec:scope})", F("blur_grid_min_sv") > 1e-7)
word("blur injective on the grid", "It is nonzero at every severity we use", F("blur_grid_min_sv") > 1e-7)
check("blur first singular severity", "the first at $t \\approx @$", F("blur_first_singular_t"))
word("first singular severity lies between grid points", "singular at isolated severities between grid points",
     1.0 < F("blur_first_singular_t") < 2.0)  # 1 and 2 are adjacent grid severities
check("blur cond t=0.25", "condition\nnumber $@$ at $t = 0.25$", op["0.25"]["cond_2d"])
check_sci("blur cond t=1", "$@$ at $t = 1$ and $1.5", op["1.0"]["cond_2d"])
check_sci("blur cond t=2", "and $@$ at\n$t = 2$, against", op["2.0"]["cond_2d"])
check_sci("float32 precision", "machine\nepsilon of $@$", F("float32_eps"))
cd = F("blur_composition_dev")
check("composition 0.05+0.05", "deviates from one blur of\n$t = 0.1$ by $@$", cd["0.05+0.05"])
check("composition 0.05+0.05 (Section 3.4)", "semigroup composition at very small severities (by $@$ in relative\noperator norm at $t = 0.05 + 0.05$", cd["0.05+0.05"])
check("composition 0.25+0.25", "falling to $@$ at\n$t = 0.25 + 0.25$", cd["0.25+0.25"])
check_pow("composition 0.5+0.5", "and $@$ at $0.5 + 0.5$", cd["0.5+0.5"], exact=False)
check("sampled kernel variance", "a Gaussian\nof variance $@$ sampled at integer pixels has an effective variance of\n$@$",
      2 * 0.05, F("sampled_kernel_var_t005"))

# =========================================================================== protocol
# the main run (review 25) ran in tent_fixed (noise) and the oct3 runner (blurs and fog), the SGD run in
# BN_SCRIPT; a setting the paper states for both must be the same in all three scripts
_MAIN_SCRIPTS = ("kaggle_tent_fixed/tent_fixed_kaggle.py", "kaggle_oct3_runner/runner.py")


def mconst(pattern):
    vals = {const(p_, pattern) for p_ in _MAIN_SCRIPTS + (BN_SCRIPT,)}
    return vals.pop() if len(vals) == 1 else float("nan")


design("TENT batch", "in batches of $@$ images", mconst(r"^TENT_BATCH = (\d+)"))
tent_sgd = re.search(r"torch\.optim\.SGD\(params, lr=TENT_LR, momentum=([\d.]+)\)", src(BN_SCRIPT))
# the main run: TENT and EATA with Adam (tent_fixed for noise, the oct3 runner's adam_main job for the rest)
_ADAM_SCRIPTS = _MAIN_SCRIPTS
_ADAM_LR = (const(_ADAM_SCRIPTS[0], r"^TENT_LR = ([\de.-]+)")
            if len({const(p_, r"^TENT_LR = ([\de.-]+)") for p_ in _ADAM_SCRIPTS}) == 1
            and all("torch.optim.Adam(params, lr=TENT_LR)" in src(p_) for p_ in _ADAM_SCRIPTS) else -1)
check_pow("TENT lr (main run, Adam)", "In our \\emph{main run} (all four families, three seeds; Table~\\ref{tab:runs} lists the\nmain CIFAR-10 training runs) TENT uses\nAdam at learning rate $@$", _ADAM_LR, cls="design")
# (review 26) the third training, named once: the v2fix run, TENT at SGD, no BN-adapt arm
word("the earlier run: TENT at SGD, a third training", "An \\emph{earlier\nrun}, with TENT also at SGD, serves only as a third training",
     all(os.path.exists(os.path.join(ROOT, f"kaggle_cifar10_c/output_seed{s}_v2fix")) for s in (1, 2, 3))
     and "kaggle_cifar10_c/output_seed{s}_v2fix" in src("paper/facts.py")
     and "err_bnadapt" not in load("kaggle_cifar10_c/output_seed1_v2fix/cifar10_c_results_seed1_v2fix.jsonl")[0]
     and "momentum=0.9" in src("kaggle_cifar10_c/cifar10_c_kaggle.py"), cls="design")
word("main run: the files behind it", "In our \\emph{main run} (all four families, three seeds; Table~\\ref{tab:runs} lists the\nmain CIFAR-10 training runs) TENT uses",
     F("main_files") == sorted(os.path.relpath(p_, ROOT) for p_ in glob.glob(os.path.join(ROOT, "oct3/adam-main-s[0-9]/output/cifar10_c_results_adam_main_seed*.jsonl")))
     + [f"kaggle_tent_fixed_s{s}/output/cifar10_c_results_tentfixed_seed{s}.jsonl" for s in (1, 2, 3)]
     and len(F("main_files")) == 6 and all(src(p_) for p_ in F("main_files"))
     and all(x in src("paper/facts.py") for x in ('_run_facts(R, "")', '_run_facts(R_SGD, "sgd_")', '_cert_all(R, "")')), cls="design")
design("TENT SGD (the SGD run)", "A separate run, the \\emph{SGD run}, used SGD with\nmomentum $@$ at the same learning rate",
       float(tent_sgd.group(1)) if tent_sgd and const(BN_SCRIPT, r"^TENT_LR = ([\de.-]+)") == _ADAM_LR else -1)
design("EATA E0", "$H_0 = @\\ln C$", mconst(r"^EATA_E0 = ([\d.]+) \* math\.log"))
design("EATA Fisher n", "over $@$ labelled clean images", mconst(r"^EATA_FISHER_N = (\d+)"))
design("EATA alpha", "We use $\\alpha = @$", mconst(r"^EATA_FISHER_ALPHA = ([\d.]+)"))
noted("EATA alpha is the default", "EATA's default", "fisher_alpha defaults to 2000 in the official EATA code (checked against its repository)")
design("DANN lambda_max in the reported runs", "$\\lambda_{\\max} = @$ in the reported\nDANN runs",
       1.0 if "lambd = 2.0 / (1.0 + np.exp(-10 * p)) - 1.0" in src("kaggle_cifar10_c_dann/cifar10_c_dann_kaggle.py") else -1)
word("DANN schedule", "$\\lambda(\\tau) = \\lambda_{\\max}\\bigl(2/(1 + e^{-10\\tau}) - 1\\bigr)$,\n$\\tau$ the fraction of training completed",
     "2.0 / (1.0 + np.exp(-10 * p)) - 1.0" in src("kaggle_cifar10_c_dann/cifar10_c_dann_kaggle.py")
     and "p = step / max(1, total_steps)" in src("kaggle_cifar10_c_dann/cifar10_c_dann_kaggle.py"), cls="design")
design("split", "train/test split\n($@/@$)", const(BN_SCRIPT, r"^N_TRAIN_IMG = (\d+)"), const(BN_SCRIPT, r"^N_TEST_IMG = (\d+)"))
word("stem", "($3\\times3$\nstride-1 stem, no max-pooling)", "nn.Conv2d(3, 64, 3, 1, 1, bias=False)" in src(BN_SCRIPT), cls="design")
design("training recipe", "(Nesterov momentum $@$, weight decay\n$5\\times10^{-4}$, learning rate $@$ with cosine annealing, batch size @, @\nepochs)",
       const(BN_SCRIPT, r"^MOMENTUM = ([\d.]+)"), const(BN_SCRIPT, r"^LR = ([\d.]+)"),
       const(BN_SCRIPT, r"^BATCH_SIZE = (\d+)"), const(BN_SCRIPT, r"^EPOCHS = (\d+)"))
check_sci("weight decay", "weight decay\n$@$", const(BN_SCRIPT, r"^WEIGHT_DECAY = ([\de.-]+)"), cls="design")
design("val split", "on a $@\\%$ validation\nsplit", 100 * const(BN_SCRIPT, r"val_frac=([\d.]+)\)"))
design("CIFAR fog (setup)", "fog family uses $a = @$, $\\sigma_{\\text{fog}} = @$ and white\nhaze point $A = @$",
       1.0 if "decay = np.exp(-t)" in src(BN_SCRIPT) else -1, const(BN_SCRIPT, r"^FOG_SIGMA = ([\d.]+)"),
       const(BN_SCRIPT, r"^        A = ([\d.]+)$"))

import ast as _ast
def _calls(path):
    return {getattr(n.func, "attr", getattr(n.func, "id", "")) for n in _ast.walk(_ast.parse(src(path))) if isinstance(n, _ast.Call)}
import glob as _gl
_ship = sorted(os.path.relpath(p_, ROOT) for p_ in _gl.glob(os.path.join(ROOT, "kaggle_*", "*.py")) if "dsprites" not in p_)
word("no clipping in any experiment script", "Corrupted\nimages are kept unclipped",
     len(_ship) > 10 and not any({"clip", "clamp", "clip_", "clamp_"} & _calls(p_) for p_ in _ship), cls="design")
# =========================================================================== sanity checks
word("noise check class variance", "the class-conditional variance is $\\gamma^2(t) = \\gamma_0^2 + 2t$",
     "return SIGMA0**2 + 2 * t" in src("kill_test.py"), cls="design")
design("noise check setup", "We use two classes in two dimensions,\nwith $\\rho = @$ and $\\gamma_0 = @$",
       const("kill_test.py", r"MU2 = np\.array\(\[0\.0, 0\.0\]\), np\.array\(\[([\d.]+), 0\.0\]\)"),
       const("kill_test.py", r"^SIGMA0 = ([\d.]+)"))
check("noise check frozen", "(at most\n$@$ in magnitude)", F("kt_noise_delta_max"), rnd="up")
design("asym prior", "With unequal priors ($\\pi_0 = @$, $\\pi_1 = @$) the Bayes", const("kill_test_asym.py", r"^PI0, PI1 = ([\d.]+),"),
       const("kill_test_asym.py", r"^PI0, PI1 = [\d.]+, ([\d.]+)"))
check("asym thresholds", "keeps\nits threshold ($@$, against $@$ for the clean Bayes rule",
      KT_ASYM["c_frozen"], KT_ASYM["c_star_0"])
asym_train = [r for r in KA.values() if r["is_train_severity"]]
word("asym below 0.001 in training range", "below $0.001$\ninside the training range", max(r["delta_pred"] for r in asym_train) < 0.001)
check("asym gap at t=10", "and $@$ at $t = 10$", KA[10.0]["delta_pred"])
word("asym gap max is at t=10", "and $0.160$ at $t = 10$", max(KA.values(), key=lambda r: r["delta_pred"])["t"] == 10.0)
check("asym match", "matches it to\nwithin $@$ at every severity, and the oracle is within $@$", F("kt_asym_predmiss_max"), F("kt_asym_slack_max"), rnd="up")
design("fog check setup", "In the fog check, with $a = @$, $\\sigma_{\\text{fog}} = @$\nand the haze point midway",
       1.0 if "np.exp(-t)" in src("kill_test_fog.py") else -1, const("kill_test_fog.py", r"^FOG_SIGMA = ([\d.]+)"))
check("sanity oracle noise and fog", "the retrained linear oracle is\nwithin $@$ and $@$ of $R^*(t)$. By symmetry", F("kt_noise_slack_max"), F("kt_fog_slack_max"), rnd="up")
check("fog check R* at 20", "$R^*(t) = @$ at\n$t = 20$", [r for r in KF if r["t"] == 20.0][0]["r_star_closed"])
word("fog check haze midway", "the haze point midway between the means",
     "A = np.array([1.5, 0.0])" in src("kill_test_fog.py") and "np.array([3.0, 0.0])" in src("kill_test_fog.py"), cls="design")

# =========================================================================== CIFAR-10: blur pair
# each family has its own frozen model, trained in run_family on that family's low severities (both scripts)
_own_frozen = all("frozen_model = train_model(x_frozen_train, y_frozen_train)" in src(f) and "def run_family(" in src(f)
                  for f in ("kaggle_cifar10_c_bnadapt/cifar10_c_bnadapt_kaggle.py",
                            "kaggle_cifar10_c_bnadapt_blurheat/cifar10_c_bnadapt_blurheat_kaggle.py"))
# the abstract no longer says "one per blur" (review 18, C1 rule ii); it stays in the contributions and Section 5.2
word("contribution: one frozen model per blur", "frozen ResNet-18\nmodels (one per blur)", _own_frozen, cls="design")
word("blur pair: one frozen model per blur", "their frozen ResNet-18 models (one per blur,", _own_frozen, cls="design")
# (review 20) the single-model blur rerun replaced the "one frozen model per blur" limitation (Section 5.2)
check("blur pair frozen", "Section~\\ref{sec:setup}) to nearly the same error, $@$ and $@$, and a report",
      F("gauss_blur_t2_frozen"), F("blur_heat_t2_frozen"))
check("blur pair BN", "(BN-adapt) removes $@$ of the error under deterministic blur and $@$\nunder heat-equation blur",
      F("gauss_blur_t2_bn_removes"), F("blur_heat_t2_bn_removes"))
bps = F("blur_ratio_bn_per_seed")
check("blur pair ratio", "a $@$-fold ratio in three-seed means (between $@$ and\n$@$ in individual seeds)",
      F("blur_ratio_bn"), min(bps.values()), max(bps.values()))
word("blur pair: found in the SGD run, repeated in the main run", "The blur pair was first found here and repeated in the main run",
     F("sgd_blur_ratio_bn") > 2 and F("blur_ratio_bn") > 2 and all(
         F(f"{fam}_t2_{k}") != F(f"sgd_{fam}_t2_{k}") for fam in ("gauss_blur", "blur_heat") for k in ("oracle", "frozen", "bn_removes")))
_gd = F("gauss_blur_t2_frozen") - F("gauss_blur_t2_oracle")
_gh = F("blur_heat_t2_frozen") - F("blur_heat_t2_oracle")
_fd, _fh = F("gauss_blur_t2_bn_removes") / _gd, F("blur_heat_t2_bn_removes") / _gh
word("contribution: the ratio is the product of the two factors", "Measured against the oracle, the avoidable gap itself is",
     math.isclose(_gd / _gh * _fd / _fh, F("blur_ratio_bn"), rel_tol=1e-9))
check("discussion: tightness of BN-adapt's lower bound", "its oracle-measured tightness (the recovered fraction)\ndiffered $@$-fold between our blurs", _fd / _fh)
word("discussion: zero padding opened a gap", "with zero padding BN-adapt itself opened a\ngap between matched members",
     all(r["bn_gap"] > 0.05 for r in F("fjf_adapt")))
check("blur pair decomposition", "avoidable gap $\\Delta_{\\text{frozen}}$ is $@$ times larger under deterministic blur\n($@$ against $@$), and BN-adapt recovers $@\\%$ of that gap under\ndeterministic blur but only $@\\%$ under heat-equation blur, a factor of $@$",
      _gd / _gh, _gd, _gh, 100 * _fd, 100 * _fh, _fd / _fh)
check("abstract: blur ratio", "statistics removes $@$ times as much error under noise-free as under noisy blur", F("blur_ratio_bn"))
# (JMLR 200-word abstract, 27 November) "abstract: blur factor split", "abstract: only part of the factor lies in the
# oracle gap" and "abstract: the reference is recipe-relative" removed with their clause; the 2.3 is stated and
# checked in the contributions, Section 5.2 and the conclusion
check("contribution: blur factor split", "the avoidable gap itself is\n$@$ times larger under deterministic blur", _gd / _gh)
check("conclusion: blur factor split", "and a $@$-fold one in\noracle-measured avoidable error", _gd / _gh)
check("blur pair left after BN", "after BN-adapt, $@$ and $@$ remain above the\nrespective oracles",
      _gd - F("gauss_blur_t2_bn_removes"), _gh - F("blur_heat_t2_bn_removes"))
check("blur pair TENT", "TENT removes $@$ against $@$", F("gauss_blur_t2_tent_removes"), F("blur_heat_t2_tent_removes"))

# =========================================================================== recovered fractions
_fx = F("fixed")
_noise_adam = {t: _fx[t]["rec"] for t in _fx if _fx[t].get("d_frozen", 0) >= 0.05 and "rec" in _fx[t]}
_am = F("adam_main")
check("recovered Adam", "TENT recovers $@\\%$ to\n$@\\%$ of the gap measured against the oracle under noise, $@\\%$ to $@\\%$ under\nheat-equation blur, $@\\%$ to $@\\%$ under fog, and $@\\%$ to $@\\%$ in the\ncontrol",
      min(_noise_adam.values()), max(_noise_adam.values()),
      *[F(f"rec_adam_{f}_{e}") for f in ("blur_heat", "fog_beer_lambert", "gauss_blur") for e in ("min", "max")])
check("recovered Adam threshold", "where that gap is at\nleast $@$", 0.05)
word("threshold excludes exactly the small gaps", "where that gap is at\nleast $0.05$",
     sorted(_noise_adam) == ["0.05", "0.1", "0.2"] and F("adam_main_seeds") == [1, 2, 3])
check("recovered SGD", "In the SGD run they are $@\\%$ to $@\\%$,\n$@\\%$ to $@\\%$, $@\\%$ to $@\\%$ and $@\\%$ to $@\\%$",
      *[F(f"rec_sgd_{f}_{e}") for f in ("gauss_noise", "blur_heat", "fog_beer_lambert", "gauss_blur") for e in ("min", "max")])
check("blur pair: slack in the deterministic arm", "which under deterministic blur is at least $@$ if its\nBayes risk is flat and at least $@$ without that assumption",
      F("control_slack_t2_joint")[0], min(F("control_witness200")["cert"]), rnd="down")
check("control correction", "slack\nadds at least $@$ to the true gap in every seed of the main run", F("control_slack_t2_joint")[0], rnd="down")
check("control fraction", "recovered\nfraction falls from $@\\%$ to at most $@\\%$", F("rec_gauss_blur", "2.0"), F("control_rec_t2_corrected_joint"), rnd=[None, "up"])
check("control fraction, witness", "without that assumption, the 200-epoch\nwitness of Section~\\ref{sec:oracle} gives at most $@\\%$", F("control_rec_t2_corrected_witness"), rnd="up")
# (review 28) "recovered fractions: the main run is the Adam run, as planned" left with its sentence (Section 4.3 and
# Appendix A say it); Appendix A's sentence is checked by "appendix A: TENT document required regenerated tables"
_bt = {k: v["bn_minus_tent"] for k, v in _am.items() if "bn_minus_tent" in v}
_heat_ge = [v for k, v in _bt.items() if k.startswith("blur_heat") and float(k.split("@")[1]) >= 0.5]
check("Adam BN-TENT heat", "TENT beats BN-adapt by $@$ to $@$ under heat-equation blur at every", min(_heat_ge), max(_heat_ge))
word("heat gap the same at every t>=0.5", "under heat-equation blur at every\n$t \\ge 0.5$", len(_heat_ge) == 3 and max(_heat_ge) - min(_heat_ge) < 0.001)
check("Adam BN-TENT fog/control", "by $@$ under fog at $t = 1$, and by $@$ and $@$ in the\ncontrol at $t = 1$ and $t = 2$",
      _bt["fog_beer_lambert@1.0"], _bt["gauss_blur@1.0"], _bt["gauss_blur@2.0"])
_named = {"blur_heat@0.5", "blur_heat@1.0", "blur_heat@2.0", "fog_beer_lambert@1.0", "gauss_blur@1.0", "gauss_blur@2.0"}
check("Adam BN-TENT elsewhere", "elsewhere they differ by at most $@$", max(abs(v) for k, v in _bt.items() if k not in _named), rnd="up")
_dha = F("dann_heat_vs_tent_adam")

# =========================================================================== tables (main text)
# R_ is the SGD run, R_M the main run (Adam), both read here from the result files
R_, DANN, R_M = {}, {}, {}
for p_ in sorted(glob.glob(os.path.join(ROOT, "oct3/adam-main-s[0-9]/output/cifar10_c_results_adam_main_seed*.jsonl"))):
    for r in load(os.path.relpath(p_, ROOT)):
        R_M.setdefault(({"blurfft_s15_a01": "blur_heat"}.get(r["family"], r["family"]), r["t"]), {})[r["seed"]] = r
for s in (1, 2, 3):
    for r in load(f"kaggle_tent_fixed_s{s}/output/cifar10_c_results_tentfixed_seed{s}.jsonl"):
        R_M.setdefault((r["family"], r["t"]), {})[s] = r
for s, d in {1: "kaggle_cifar10_c_bnadapt/output_seed1", 2: "kaggle_cifar10_c_bnadapt/output_seed2",
             3: "kaggle_cifar10_c_bnadapt_b/output_seed3"}.items():
    for r in load(f"{d}/cifar10_c_results_bnadapt_seed{s}.jsonl"):
        R_.setdefault((r["family"], r["t"]), {})[s] = r
for s, d in {1: "kaggle_cifar10_c_bnadapt_blurheat/output_seed1", 2: "kaggle_cifar10_c_bnadapt_blurheat/output_seed2",
             3: "kaggle_blurheat_bnadapt_s3/output_seed3"}.items():
    for r in load(f"{d}/cifar10_c_results_bnadapt_blurheat_seed{s}.jsonl"):
        R_.setdefault((r["family"], r["t"]), {})[s] = r
for s in (1, 2, 3):
    for r in load(f"kaggle_cifar10_c_dann/output_seed{s}_v2fix/cifar10_c_results_dann_seed{s}_v2fix.jsonl"):
        DANN.setdefault((r["family"], r["t"]), {})[s] = r["err_dann"]
for s, d in {1: "kaggle_cifar10_c_dann_blurheat/output_seed1", 2: "kaggle_dann_blurheat_s2/output_seed2",
             3: "kaggle_dann_blurheat_s3/output_seed3"}.items():
    for r in load(f"{d}/cifar10_c_results_dann_blurheat_seed{s}.jsonl"):
        DANN.setdefault((r["family"], r["t"]), {})[s] = r["err_dann"]
rows = []
for name, k in [("Gaussian noise ($t{=}0.2$)", ("gauss_noise", 0.2)), ("Heat-equation blur ($t{=}2.0$)", ("blur_heat", 2.0)),
                ("Fog ($t{=}1.0$)", ("fog_beer_lambert", 1.0)), ("Fog ($t{=}2.0$)", ("fog_beer_lambert", 2.0)),
                ("Fog ($t{=}4.0$)", ("fog_beer_lambert", 4.0)), ("Deterministic blur ($t{=}2.0$)", ("gauss_blur", 2.0))]:
    v = R_[k]
    cells = [ms([v[s]["delta_frozen"] for s in v]), ms([v[s]["delta_bnadapt"] for s in v]),
             ms([DANN[k][s] - v[s]["err_oracle"] for s in v]),
             ms([v[s]["delta_tent"] for s in v]), ms([v[s]["delta_eata"] for s in v])]
    rows.append(name + " & " + " & ".join(cells) + r" \\")
check("caption cross-run oracle", "oracles differ between runs by up to $@$", F("oracle_cross_run_max"), rnd="up")
check("caption fog t=4 oracle", "At fog $t=4$ the oracle is at $@$, near chance ($@$)",
      sum(v["err_oracle"] for v in R_M[("fog_beer_lambert", 4.0)].values()) / 3, 1 - 1 / const(BN_SCRIPT, r"^N_CLASSES = (\d+)"))
_ho = [(f, t) for (f, t), v in R_M.items() if not v[1]["is_train_severity"]]
_mm = lambda k, f, t: sum(R_M[(f, t)][s_][k] for s_ in (1, 2, 3)) / 3
# captions of the two run tables
check_pow("main table caption: Adam", "TENT and EATA use Adam at $@$, one step per batch", _ADAM_LR, cls="design")
design("SGD table caption: momentum", "SGD run: TENT and EATA at SGD, momentum $@$,", float(tent_sgd.group(1)) if tent_sgd else -1)
check_pow("SGD table caption: lr", "momentum $0.9$, $@$, one step per batch", const(BN_SCRIPT, r"^TENT_LR = ([\de.-]+)"), cls="design")
_r27 = src("rules/2026-10-27_blur_full_budget.md")
design("blur-budget caption: the rule", "calls the result replicating if $R > @$ in every seed and $R \\ge @$ from seed means",
       1 if "R > 1 in every seed and R ≥ 2 from three-seed means" in _r27 else -1, 2 if "R ≥ 2 from three-seed means" in _r27 else -1)
check("figure 1: TENT and EATA within BN-adapt", "TENT and EATA, with Adam, stay within $@$ of BN-adapt",
      max(abs(_mm("err_bnadapt", f, t) - _mm(k, f, t)) for f, t in _ho for k in ("err_tent", "err_eata")), rnd="up")
word("figure 1: ahead at most held-out severities", "and are ahead of it at most held-out severities",
     len(_ho) == 16 and all(sum(_mm("err_bnadapt", f, t) > _mm(k, f, t) for f, t in _ho) >= 12 for k in ("err_tent", "err_eata"))
     and "kaggle_tent_fixed_s{s}" in src("paper/make_figures.py") and "adam-main-s[0-9]" in src("paper/make_figures.py"), cls="design")
word("figure: sd shading", "mean over three seeds with $\\pm1$ standard deviation shading",
     "fill_between" in src("paper/make_figures.py"), cls="design")

# =========================================================================== oracle reliability
eq = F("fog_noise_eq")
argmax_t = max((t for t in eq if "diff" in eq[t]), key=lambda t: abs(eq[t]["diff"]))
check("fog-noise mean/max", "differ\nby $@$ on average in three-seed means (over all five rows, $t = 0$ included),\nat most $@$ (fog $t = 0.1$)",
      F("fog_noise_mean_absdiff"), F("fog_noise_max_absdiff"))
word("fog-noise mean over all five rows", "(over all five rows, $t = 0$ included)", len([t for t in eq if "diff" in eq[t] and eq[t]["diff"] is not None]) == 5 and "0.0" in eq)
word("fog-noise max at t=0.1", "at most $0.0119$ (fog $t = 0.1$)", float(argmax_t) == 0.1)
# (review 26) the run-to-run change is the largest over all noise and fog severities, main run against SGD run
check("fog-noise against run-to-run change", "slightly more than the largest change of a noise or\nfog oracle's three-seed mean between the main and the SGD run ($@$, over all\ntheir severities)",
      F("oracle_mean_cross_run_max_noise_fog"))
word("fog-noise: slightly more than run-to-run", "slightly more than the largest change of a noise or",
     1 < F("fog_noise_max_absdiff") / F("oracle_mean_cross_run_max_noise_fog") < 1.25
     and "for (f, t) in R if f in (\"gauss_noise\", \"fog_beer_lambert\"))" in src("paper/facts.py"))
check("fog-noise t=0", "where both see the same clean images, they differ by\n$@$", abs(F("fog_noise_t0_diff")))
word("noise curve concave", "along the concave noise\ncurve", F("noise_oracle_concave"))
# "agrees": within about the change of one family's oracle between two trainings (review 25; it was < 0.01 in the SGD run)
_fn_agree = F("fog_noise_max_absdiff") < 1.25 * F("oracle_mean_cross_run_max_noise_fog") and F("sgd_fog_noise_max_absdiff") < 0.01
word("fog and noise oracles agree to about run-to-run variation", "Fog and noise oracles thus agree to about run-to-run variation in our\nmain family", _fn_agree)
word("conclusion: fog and noise oracles agree to about run-to-run variation", "Fog and noise\noracles agree to about run-to-run variation in our main family, but the oracle is\ncertifiably loose", _fn_agree)
word("conclusion and abstract: loose for the 15-epoch recipe", "certifiably loose on images for our\n15-epoch recipe", F("cert_all_pos") > 0 and F("cert_all_by_joint200") > 0)
# round 22: "loose on images" left the abstract for length (Sections 5.4 and 5.5 and the conclusion state it)
word("introduction: cross-family alone certifies little beyond chance", "cross-family equivalences alone certify little beyond chance",
     F("cert_dissipative_tail") > 0.05 and F("sgd_cert_dissipative_tail") > 0.05)
diffuse_dev = max(abs(abl[k]["oracle"] - abl[k]["noise_oracle"]) for k in abl if k.startswith("fog_diffuse") and "noise_oracle" in abl[k])
drift_devs = [abl[k]["oracle"] - abl[k]["noise_oracle"] for k in abl
              if k.startswith("fog_drift") and "noise_oracle" in abl[k] and not k.endswith("@0.0")]
check("ablation vs noise", "diffusion-dominated regime's oracle agrees within $@$ and the drift-dominated regime's\nsits $@$ to $@$ above",
      diffuse_dev, min(drift_devs), max(drift_devs), rnd=["up", None, None])
_dd_m = max(abs(abl[k]["oracle"] - abl[k]["noise_oracle_main"]) for k in abl if k.startswith("fog_diffuse") and "noise_oracle_main" in abl[k])
_dr_m = [abl[k]["oracle"] - abl[k]["noise_oracle_main"] for k in abl
         if k.startswith("fog_drift") and "noise_oracle_main" in abl[k] and not k.endswith("@0.0")]
check("ablation vs the main run's noise oracle", "(with the main run's noise oracle, $@$ and $@$ to $@$)", _dd_m, min(_dr_m), max(_dr_m), rnd=["up", None, None])
word("ablation: same reading with either noise oracle", "The ``noise-equivalent oracle'' is the SGD run's noise oracle at the same Bayes risk",
     min(_dr_m) > 0 and min(drift_devs) > 0 and _dd_m < 0.02 and diffuse_dev < 0.02
     and 'row["noise_oracle"] = noise_interp("err_oracle", tn, R_SGD)' in src("paper/facts.py"))
nt_grid = sorted(t for f, t in R_M if f == "gauss_noise")
drift_pts = [k for k in abl if k.startswith("fog_drift") and not k.endswith("@0.0") and "noise_oracle" in abl[k]]
diff_pts = [k for k in abl if k.startswith("fog_diffuse") and not k.endswith("@0.0") and "noise_oracle" in abl[k]]
word("three of four drift points low", "Of the four drift points with a noise equivalent on the grid, three\nlie between the first two noise grid points",
     len(drift_pts) == 4 and sum(abl[k]["t_noise"] < nt_grid[1] for k in drift_pts) == 3)
word("interpolation least reliable there", "where the linear interpolation is\nleast reliable",
     max(range(len(F("noise_oracle_slopes")) - 1), key=lambda i: F("noise_oracle_slopes")[i] - F("noise_oracle_slopes")[i + 1]) == 0)
sl = F("noise_oracle_slopes")
check_table("tab:fog-noise", [f"{float(t):.2f} & {_hu(eq[t]['t_noise'], 4)} & {_hu(eq[t]['fog_oracle'], 4)} & "
                              f"{_hu(eq[t]['noise_oracle'], 4)} & ${_hu(eq[t]['diff'], 4, True)}$ \\\\"
                              for t in ("0.0", "0.1", "0.25", "0.5", "1.0")])
check("fog-noise caption", "corresponds to $t_{\\text{noise}} = @$ and $@$, outside", F("fog_t2_tnoise"), F("fog_t4_tnoise"))
cc = F("control_oracle_curve")
check("control curve", "held-out severities, $@$, $@$,\n$@$ and $@$ at $t = 0.25, 0.5, 1, 2$ ($@$ at $t = 0$)",
      cc["0.25"], cc["0.5"], cc["1.0"], cc["2.0"], cc["0.0"])
check("control slack bound", "the oracle at $t = 2$ lies above the Bayes risk by at least\n$@$ in the three-seed means and, with jointly corrected margins, by at least $@$ to $@$ in the\nthree seeds", F("control_slack_t2"), F("control_slack_t2_joint")[0], F("control_slack_t2_joint")[-1], rnd="down")
WF = {r["t"]: r for r in load("kaggle_wiener_fixed/output/wiener_test_results.jsonl")}
WL = F("wiener_lfl")
LFL = "kaggle_oct3_wiener/wiener_lfl.py"
LFL_GRID = eval(re.search(r"^EPS_GRID = (\[.*\])", src(LFL), re.M).group(1))
# first test (appendix table)
check_pow("first test best eps", "Its best regularizer, $\\varepsilon = @$, sat\nat the edge", WF[1.0]["best_eps"])
check("first test results", "The best witness error was\n$@$ at $t = 1$ and $@$ at $t = 2$, against the oracle's $@$ and\n$@$",
      W["1.0"]["best"], W["2.0"]["best"], W["1.0"]["oracle"], W["2.0"]["oracle"])
check_pow("first test grid low", "$\\varepsilon$ from $@$ to", min(float(e) for e in WF[1.0]["err_wiener"]), cls="design")
check_pow("first test grid high", "and $\\varepsilon$ from $10^{-4}$ to\n$@$. Its oracle came from the SGD run", max(float(e) for e in WF[1.0]["err_wiener"]), cls="design")
word("first test eps at the grid edge", "sat\nat the edge of the grid searched",
     WF[1.0]["best_eps"] == WF[2.0]["best_eps"] == min(float(e) for e in WF[1.0]["err_wiener"]))
check("wiener gain cap", "$1/(2\\sqrt{\\varepsilon}) = @$", F("wiener_gain_cap", "0.0001"))
check_pow("wiener sqrt eps", "$\\sqrt{\\varepsilon} = @$", math.sqrt(WF[1.0]["best_eps"]))
hs = F("wiener_half_suppressed_frac")
check("wiener suppressed fraction", "which is $@\\%$ of the modes\nat $t = 1$ and $@\\%$ at $t = 2$", 100 * hs["1.0"], 100 * hs["2.0"])
rows = []
for t in sorted(WF):
    r = WF[t]
    cells = [f"{r['err_naive']:.4f}"] + [f"{r['err_wiener'][e]:.4f}" for e in ("0.0001", "0.001", "0.01", "0.1")] + \
            [f"{r['err_wiener_best']:.4f}", f"{W[str(t)]['oracle']:.4f}"]
    rows.append(f"{t:.2f} & " + " & ".join(cells) + r" \\")
# like-for-like repeat
check_pow("repeat grid low", "regularizer selected from $[@,", min(LFL_GRID), cls="design")
check_pow("repeat grid high", ", @]$ on a split disjoint from the", max(LFL_GRID), cls="design")
word("three seeds", "uses\nthe same periodic FFT operator for witness and oracle, three seeds", F("wiener_lfl_seeds") == [1, 2, 3])
word("witness ahead everywhere, every seed", "beats the blur oracle retrained in the same run (for\nthe periodic implementation of the control) at every held-out severity in every seed",
     all(min(WL[t]["gap"]) > 0 for t in WL if float(t) > 0))
check("repeat headline", "every seed\n(Table~\\ref{tab:wiener}): $@$ against $@$ at $t = 1$ and $@$ against\n$@$ at $t = 2$",
      WL["1.0"]["witness"][0], WL["1.0"]["oracle"][0], WL["2.0"]["witness"][0], WL["2.0"]["oracle"][0])
check("repeat certified slack", "the\noracle's slack at $t = 2$ is certified to be at least $@$,\n$@$ and $@$ in the three seeds, and at least $@$ at $t = 1$ in every\nseed",
      *WL["2.0"]["cert_slack_joint"], min(WL["1.0"]["cert_slack_joint"]), rnd="down")
word("repeat: twelve errors", "corrected jointly over the twelve\nerrors involved",
     2 * len(F("wiener_lfl_seeds")) * len([t for t in WL if float(t) in (1.0, 2.0)]) == 12
     and "0.05 / 12" in src("paper/facts.py"), cls="design")
check("float32 cost", "Storage precision matters too: rounding to \\texttt{float32} costs the witness nothing measurable up to\n$t = 1$ and $@$ at $t = 2$",
      WL["2.0"]["f32_cost"])
word("nothing measurable up to t=1", "nothing measurable up to $t = 1$",
     max(abs(WL[t]["f32_cost"]) for t in ("0.25", "0.5", "1.0")) < 0.001)
check("float64 at t=2", "get\nerror $@$, against $@$ without blur", WL["2.0"]["witness_f64"][0], WL["0.0"]["naive"][0])
_g64 = [float(x) for x in re.search(r"^EPS_GRID_F64 = \[([^\]]*)\]", src("kaggle_oct3_wiener/wiener_lfl.py"), re.M).group(1).split(",")]
check_pow("float64 grid low end", "chosen from\n$[@, 10^{-4}]$", min(_g64), cls="design")
check_pow("float64 grid high end", "$[10^{-20}, @]$, sits at the grid edge", max(_g64), cls="design")
word("float64: edge value selected at t = 2", "sits at the grid edge at $t = 2$", all(e == min(_g64) for e in WL["2.0"]["eps_f64"]))
check("float64: a wider grid would likely lower the error", "so a wider grid would likely\nlower $@$", WL["2.0"]["witness_f64"][0])


def _pm(x):
    return f"${_hu(x[0], 3)} \\pm {_hu(x[1], 3)}$"


rows = []
for t in ("0.0", "0.25", "0.5", "1.0", "2.0"):
    r = WL[t]
    rows.append(f"{float(t):.2f} & {_pm(r['naive'])} & " + (f"{_pm(r['witness'])} & {_pm(r['witness_f64'])}" if float(t) > 0 else "--- & ---")
                + f" & {_pm(r['oracle'])} \\\\")
check_table("tab:wiener", rows)
check("monotonicity count", "at all\n$@\\times@\\times@ = @$", 3, 3, 6, F("mono_total"))
word("monotonicity all hold", "Our dissipative oracles are non-decreasing at all", F("mono_ok") == F("mono_total"))
inv = F("control_inversion_list")
ctl_ts = sorted(t for f, t in R_M if f == "gauss_blur")
held = [x for x in inv if x[1] >= 0.25]
worst = min(inv, key=lambda x: x[3])
t0s = F("control_t0_seeds")
others = sorted(t0s[:worst[0] - 1] + t0s[worst[0]:])
check("monotonicity: control inversions per seed", "per seed it decreases in $@$ of $@$ comparisons,\nthe largest drop $@$",
      F("control_inversions"), F("control_comparisons"), F("control_inversion_max"))
word("monotonicity: all seven control severities", "(over all seven severities, per seed", len(ctl_ts) == 7, cls="design")
word("monotonicity: control means rise", "the control oracle's three-seed means also rise over its held-out\nseverities",
     all(mean([v["err_oracle"] for v in R_M[("gauss_blur", a)].values()]) < mean([v["err_oracle"] for v in R_M[("gauss_blur", b)].values()])
         for a, b in zip([t for t in ctl_ts if t >= 0.25], [t for t in ctl_ts if t >= 0.25][1:])))
_ctl_held = [t for t in ctl_ts if t >= 0.25]
_left = _gd - F("gauss_blur_t2_bn_removes")
_left_sgd = F("sgd_gauss_blur_t2_frozen") - F("sgd_gauss_blur_t2_oracle") - F("sgd_gauss_blur_t2_bn_removes")
check("control slack against what BN-adapt leaves", "about a third of the $@$ that BN-adapt leaves above the\noracle at $t = 2$", _left)
word("control slack is about a third of it", "about a third of the",
     all(0.25 < x / _left < 0.42 for x in F("control_slack_t2_joint") + [F("control_slack_t2")]))
# (review 25) the 200-epoch deterministic-blur oracle as an assumption-free witness for the control
_w = F("control_witness200")
check("control witness 200", "slack at least $@$, $@$ and $@$ in the three seeds (margins corrected\njointly over the six errors; raw differences $@$, $@$ and $@$)",
      *_w["cert"], *_w["raw"], rnd=["down"] * 3 + [None] * 3)
_corrupt = lambda path: re.search(r"\ndef corrupt\(.*?\n(?=def )", src(path), re.S).group(0)
word("control witness: a fixed classifier of the same stored data", "The 200-epoch deterministic-blur oracle of the\nsingle-model rerun (Section~\\ref{sec:cifar}) is one",
     _corrupt("kaggle_oct3_runner/runner.py") == _corrupt("kaggle_oct27_runner/runner.py")
     and "err = eval_error(oracle_model, corrupt(x_eval_raw, 2.0, fam, rng), y_eval)" in src("kaggle_oct27_runner/runner.py")
     and F("blur_oracle_full_epochs") == [const("kaggle_oct27_runner/runner.py", r"^FULL_EPOCHS = (\d+)")]
     and "_z6 * _se(_w200[s_])" in src("paper/facts.py"), cls="design")
word("control witness: Bonferroni over six errors", "(margins corrected\njointly over the six errors;", "_z6 = _norm.ppf(1 - 0.05 / 6)" in src("paper/facts.py"), cls="design")
# (review 30) "control witness: the main run's bound is the smaller" removed with the Limitations parenthesis
# ("0.107 against the SGD run's oracle"), whose source sentence in Section 5.3 had left earlier in this round
check("control witness: heat", "oracle is no better than the main run's 15-epoch one\n($@$ against $@$) and certifies nothing",
      F("blur_joint_full", "oracle_heat"), F("blur_heat_t2_oracle"))
word("control witness: heat certifies nothing", "and certifies nothing", F("heat_oracle_200_minus_15") > 0 and max(F("heat_witness200_cert")) < 0)
word("control witness: the fog counterpart", "the blur counterpart of the 15-epoch recipe's cost\ncertified for fog", F("cert_all_by_joint200") > 0)
design("control witness: 200 and 15 epochs", "Under\nheat-equation blur the @-epoch oracle is no better than the main run's @-epoch one",
       const("kaggle_oct27_runner/runner.py", r"^FULL_EPOCHS = (\d+)"), const("kaggle_oct27_runner/runner.py", r"^EPOCHS = (\d+)"))
word("control oracle rises in three-seed means", "rises monotonically in three-seed means over\nthe held-out severities",
     all(mean([v["err_oracle"] for v in R_M[("gauss_blur", a)].values()]) < mean([v["err_oracle"] for v in R_M[("gauss_blur", b)].values()])
         for a, b in zip([0.0] + _ctl_held, _ctl_held)) and len(held) > 0)

# =========================================================================== drift versus diffusion
design("ablation regimes", "\\emph{drift-dominated} regime ($a = @$, $\\sigma_{\\text{fog}} = @$) that\nstrongly attenuates contrast towards the white haze point, and a\n\\emph{diffusion-dominated} regime ($a = @$, $\\sigma_{\\text{fog}} = @$) that",
       *ablp["fog_drift"], *ablp["fog_diffuse"])
word("ablation: drift regime predicted nearly reversible, found dissipative", "The drift regime is strongly dissipative (Section~\\ref{sec:equivalence}), although we\nhad predicted it to be nearly reversible",
     "hypothesis is WRONG" in src("PREREG_v4_fog_ablation.md"))
word("ablation training ranges (default grids, Appendix E)", "models trained on each regime's own grid\nconfound the comparison with extrapolation distance",
     max(float(k.split("@")[1]) for k in abl if k.startswith("fog_drift") and abl[k]["is_train"]) == 0.5
     and max(float(k.split("@")[1]) for k in abl if k.startswith("fog_diffuse") and abl[k]["is_train"]) == 1.0)
order = [("fog_drift@1.0", "fog_diffuse@2.0"), ("fog_drift@2.0", "fog_diffuse@4.0"), ("fog_drift@3.0", "fog_diffuse@8.0")]
check("horizon headers", r"\multicolumn{2}{c}{$@\times$ horizon} & \multicolumn{2}{c}{$@\times$ horizon}",
      abl["fog_drift@1.0"]["horizon"], abl["fog_drift@2.0"]["horizon"])
check("grid-end horizons", r"& Drift ($@\times$) & Diffusion ($@\times$) \\",
      abl["fog_drift@3.0"]["horizon"], abl["fog_diffuse@8.0"]["horizon"])
word("horizons matched", "we compare the regimes at a matched\n\\emph{extrapolation horizon}",
     all(abl[a_]["horizon"] == abl[b_]["horizon"] for a_, b_ in order[:2]))

def arow(label, fn):
    return label + " & " + " & ".join(fn(abl[a_]) + " & " + fn(abl[b_]) for a_, b_ in order) + r" \\"


vh = F("abl_v_horizon")
check_table("tab:ablation", [
    r"& $t=1$ & $t=2$ & $t=2$ & $t=4$ & $t=3$ & $t=8$ \\",
    arow("Equivalent variance $v$", lambda r: _hu(r['v_eq'], 3)),
    arow("Oracle error", lambda r: _hu(r['oracle'], 3)),
    "Noise-equivalent oracle & " + " & ".join(_hu(abl[k]['noise_oracle'], 3) for p_ in order[:2] for k in p_) + r" & --- & --- \\",
    arow("Frozen error", lambda r: _hu(r['frozen'], 3)),
    arow(r"$\Delta_{\text{frozen}}$", lambda r: _hu(r['d_frozen'], 3)),
    arow("Avoidable share (lower bound)", lambda r: f"{r['avoidable_share']:.0f}\\%"),
    arow("Error TENT removes", lambda r: _hu(r['tent_removes'], 3)),
    r"$v$ / largest training $v$ & " + " & ".join(
        f"{vh[a_]:.2g}" if vh[a_] < 10 else (f"{vh[a_]:.0f}" if vh[a_] > 100 or vh[a_] > 20 else f"{vh[a_]:.1f}")
        for p_ in order for a_ in p_) + r" \\"])
check("2x pair", "($v = @$ against $@$) and does less damage ($@$ against\n$@$)",
      abl["fog_drift@1.0"]["v_eq"], abl["fog_diffuse@2.0"]["v_eq"], abl["fog_drift@1.0"]["frozen"], abl["fog_diffuse@2.0"]["frozen"])
word("2x agree", "At the $2\\times$ horizon the two orderings agree",
     (abl["fog_drift@1.0"]["v_eq"] < abl["fog_diffuse@2.0"]["v_eq"]) == (abl["fog_drift@1.0"]["frozen"] < abl["fog_diffuse@2.0"]["frozen"]))
check("4x horizon disagree", "At the $@\\times$ horizon they disagree", abl["fog_drift@2.0"]["horizon"])
check("4x pair", "equivalent variance ($@$ against $@$), so by", abl["fog_drift@2.0"]["v_eq"], abl["fog_diffuse@4.0"]["v_eq"])
word("4x disagree, oracle lower too", "and its oracle is lower as well",
     abl["fog_drift@2.0"]["oracle"] < abl["fog_diffuse@4.0"]["oracle"] and abl["fog_drift@2.0"]["frozen"] > abl["fog_diffuse@4.0"]["frozen"])
check("4x frozen", "frozen classifier at $@$ error against $@$. This", abl["fog_drift@2.0"]["frozen"], abl["fog_diffuse@4.0"]["frozen"])
vt = F("abl_v_train_max")
check("training v ranges", "the drift model saw $v$ up to $@$ and the diffusion model up to $@$", vt["fog_drift"], vt["fog_diffuse"])
check("v horizons 4x", "the drift point lies $@$ times beyond its training range and\nthe diffusion point $@$ times",
      vh["fog_drift@2.0"], vh["fog_diffuse@4.0"])
dd = F("drift_decay")
check("end pair", "equivalent variances are close ($@$ and $@$,\nthe drift point marginally higher) and the oracles agree ($@$ and $@$),\nwhile frozen error is $@$ against $@$",
      abl["fog_drift@3.0"]["v_eq"], abl["fog_diffuse@8.0"]["v_eq"], abl["fog_drift@3.0"]["oracle"], abl["fog_diffuse@8.0"]["oracle"],
      abl["fog_drift@3.0"]["frozen"], abl["fog_diffuse@8.0"]["frozen"])
word("end: drift marginally higher, same direction as frozen", "the drift point marginally higher",
     abl["fog_drift@3.0"]["v_eq"] > abl["fog_diffuse@8.0"]["v_eq"] and abl["fog_drift@3.0"]["frozen"] > abl["fog_diffuse@8.0"]["frozen"])
check("end v horizons", "larger still ($@$ against $@$)", vh["fog_drift@3.0"], vh["fog_diffuse@8.0"])
check("feature separation", "spread $@$ and $@$), while the\nfrozen models do not ($@$ and $@$)",
      F("sep_oracle_drift_end"), F("sep_oracle_diffuse_end"), F("sep_frozen_drift_end"), F("sep_frozen_diffuse_end"))
check("oracle rises", "The drift oracle rose by $@$, as much as the diffusion\noracle's $@$",
      F("abl_drift_rise"), F("abl_diffuse_rise"))
spread = [max(abl[k]["rec_per_seed"]) - min(abl[k]["rec_per_seed"]) for k in ("fog_drift@1.0", "fog_drift@2.0", "fog_drift@3.0")]
check("ablation recovered", "at most $@\\%$, $@\\%$ and $@\\%$ of the drift regime's gap at its held-out\nseverities (upper bounds; per-seed spread $@$ to $@$ points), and at most\n$@\\%$, $@\\%$ and $@\\%$ of the diffusion regime's",
      abl["fog_drift@1.0"]["rec"], abl["fog_drift@2.0"]["rec"], abl["fog_drift@3.0"]["rec"], min(spread), max(spread),
      abl["fog_diffuse@2.0"]["rec"], abl["fog_diffuse@4.0"]["rec"], abl["fog_diffuse@8.0"]["rec"])
ps = sorted(abl["fog_diffuse@2.0"]["rec_per_seed"])
check("diffuse per-seed", "per-seed fractions range from $@\\%$ to $@\\%$", ps[0], ps[2])

# =========================================================================== batch norm / TENT
check("app G: TENT and EATA agree", "(TENT and EATA to within $@$ of each other)", F("sgd_tent_eata_diff_max"), rnd="up")
check("SGD spread", "BN-adapt, TENT and EATA agree to within $@$ at\nevery held-out severity", F("sgd_bn_tent_eata_spread_max"), rnd="up")
SW = load("kaggle_tent_lrsweep/output_seed1/cifar10_c_results_tentsweep_seed2.jsonl")
cfgs = [k for k in SW[0]["errs"] if k != "bnadapt"]
design("sixteen configurations", "we pre-specified a sweep over $@$ configurations", len(cfgs))
_lrs = sorted({float(c.split("_lr")[1].split("_")[0]) for c in cfgs})
check_pow("sweep lr range low", "learning rates $@$ to", min(_lrs), cls="design")
check_pow("sweep lr range high", "to $@$, one or four steps per", max(_lrs), cls="design")
word("sweep steps one or four", "one or four steps per\nbatch)", {re.search(r"_s(\d+)_", c).group(1) for c in cfgs} == {"1", "4"}, cls="design")
word("sweep: best configuration per family", "the best configuration in each family, SGD at $10^{-2}$ (four\nsteps per batch under noise and blur, one under fog)",
     {f_: sw[f_]["best_cfg"] for f_ in sw} == {"gauss_noise": "tent_lr0.01_s4_sgd", "gauss_blur": "tent_lr0.01_s4_sgd", "fog_beer_lambert": "tent_lr0.01_s1_sgd"})
check_pow("sweep: best lr", "the best configuration in each family, SGD at $@$ (four", 0.01, cls="design")
word("sweep: single seed, held-out average", "in the sweep's single seed, averaged over\nheld-out severities",
     len({r["seed"] for r in SW}) == 1)
check("sweep best gaps", "beats BN-adapt by $@$\nunder noise, $@$ under deterministic blur and $@$ under fog",
      sw["gauss_noise"]["gap_best"], sw["gauss_blur"]["gap_best"], sw["fog_beer_lambert"]["gap_best"])
check_pow("Adam lr (Appendix G)", "In the main\nrun (Adam at $@$, three seeds)", _ADAM_LR, cls="design")
check("adam gaps", "TENT beats BN-adapt under noise by $@$,\n$@$ and $@$ at $t = 0.05, 0.1, 0.2$",
      F("fixed", "0.05", "bn_minus_tent"), F("fixed", "0.1", "bn_minus_tent"), F("fixed", "0.2", "bn_minus_tent"))
word("adam indistinguishable at 0.02", "ties at $t = 0.02$", abs(F("fixed", "0.02", "bn_minus_tent")) < 0.002)
# Section 5.6, a summary of Appendices G and H since round 20
check("5.6 summary: sweep", "A pre-specified sweep predicted that no\nsetting would beat BN-adapt by more than $@$; the best beat it by $@$ under noise\n(one seed)",
      0.01 if "by more than 0.01" in src("PREREG_v6_tent_hyperparams.md") else -1, sw["gauss_noise"]["gap_best"])
word("5.6 summary: the best is SGD under noise and the claim withdrawn", "so we withdrew the claim that entropy minimization adds nothing",
     len({r["seed"] for r in SW}) == 1 and sw["gauss_noise"]["gap_best"] > 0.01 and max(sw[f_]["gap_best"] for f_ in sw) == sw["gauss_noise"]["gap_best"])
word("5.6 summary: DANN's verdict rests on a yardstick set after the runs", "(against a run-to-run yardstick set after the runs;\nOnline Appendix~\\ref{app:dann})",
     "(set after the\nruns; below)" in BODY or bool(re.search(r"our yardstick \(set after the\s+runs; below\)", BODY)))
check_pow("5.6 summary: Adam lr", "With Adam at\n$@$, TENT beats it", _ADAM_LR, cls="design")
check("5.6 summary: Adam under noise", "TENT beats it by up to $@$ (Online Appendix",
      max(F("fixed", t, "bn_minus_tent") for t in ("0.02", "0.05", "0.1", "0.2")), rnd="up")

# =========================================================================== DANN
_dha = F("dann_heat_vs_tent_adam")
check("DANN yardstick (main)", "reaches $@$ in three-seed means, our\nyardstick", F("yardstick"), rnd="up")
check("DANN worse than the main run's TENT", "DANN is worse than the main\nrun's TENT at seven of the twelve held-out severities, by $@$ to $@$, among\nthem fog at $t = 1$, and within the yardstick at the other five, by at most $@$",
      F("dann_main_resolved_min"), F("dann_main_resolved_max"), F("dann_main_unresolved_absmax"), rnd=[None, None, "up"])
word("DANN vs main TENT: seven worse, five within, fog t=1 worse", "at seven of the twelve held-out severities",
     F("dann_main_resolved") == 7 == F("dann_main_resolved_worse") and len(F("dann_main_unresolved_keys")) == 5
     and F("dann_vs_tent_main")["fog_beer_lambert@1.0"]["resolved"] and F("dann_vs_tent_main")["fog_beer_lambert@1.0"]["diff"] > 0)
check("DANN worse", "(against SGD TENT: worse at six, by $@$ to $@$, and within the yardstick at the\nother six",
      F("dann_resolved_all_min"), F("dann_resolved_all_max"))
word("six of twelve, rest within, all fog among them", "worse at six, by",
     F("dann_resolved_all") == 6 and F("dann_resolved_all_worse") == 6
     and all(f"fog_beer_lambert@{t}" in F("dann_unresolved_all_keys") for t in (0.5, 1.0, 2.0, 4.0)))
word("heat within yardstick", "DANN and TENT, at SGD or with Adam,\nstay within the yardstick at every held-out severity (below)",
     F("dann_heat_within_yardstick"))
word("heat: DANN behind SGD TENT at t=2", "and behind at $t = 2$, and\nbehind Adam TENT", all(v > 0 for v in F("dann_heat_t2").values())
     and max(-v for tag in F("dann_heat_vs_tent") for t, v in F("dann_heat_vs_tent")[tag].items() if float(t) <= 1) == F("dann_heat_ahead_max"))
# (review 30) the heat-equation comparison is stated once, in "The yardstick"; its maximum ahead (0.0182) is the
# largest of the per-t values that "app G" checks there
check("heat DANN vs SGD and Adam TENT", "behind Adam TENT at every held-out severity, by $@$ to $@$, all within the yardstick",
      min(_dha.values()), max(_dha.values()))
word("5.6 summary: DANN no measurable edge", "DANN, which sees unlabelled target images, gives no measurable edge over TENT in our\n15-epoch protocol",
     F("dann_resolved_all") == F("dann_resolved_all_worse") and F("dann_heat_within_yardstick")
     and F("dann_main_resolved") == F("dann_main_resolved_worse"))
word("behind Adam TENT at every held-out severity", "behind Adam TENT at every held-out severity, by", len(_dha) == 4 and min(_dha.values()) > 0)
check("app G: TENT cross-run", "TENT's three-seed mean differs between the first two\nby up to $@$ at held-out severities", F("tent_cross_run_max"), rnd="up")
check("app G: SGD tracks BN", "tracks to within $@$", F("sgd_bn_tent_eata_spread_max"), rnd="up")
check("app G: BN cross-run", "differs between the SGD run and the main run by up to $@$, in the control at\n$t = 2$", F("bn_cross_run_max"), rnd="up")
word("app G: largest BN change is the control at t=2", "in the control at\n$t = 2$. Under", F("bn_cross_run_max_key") == "gauss_blur@2.0")
check("app G: yardstick", "change in a three-seed mean, $@$, is the yardstick", F("yardstick"), rnd="up")
check("app G: heat t=1 advantages", "($@$, $@$ and $@$ at $t = 1$)",
      *[-F("dann_heat_t1")[k] for k in ("sgd", "s1", "s1_rerun")])
word("app G: within the yardstick", "all within the yardstick", F("dann_heat_within_yardstick"))
dh = F("dann_heat_vs_tent")
ahead_ts = sorted({float(t) for tag in dh for t, v in dh[tag].items() if v < 0})
check("DANN heat ahead range", "against each of the three TENT estimates, by $@$ to\n$@$", F("dann_heat_ahead_min"), F("dann_heat_ahead_max"))
word("DANN heat behind at t=2", "and behind at $t = 2$", all(v > 0 for v in F("dann_heat_t2").values()))
yk = F("heat_tent_yardstick")

# =========================================================================== discussion
mf, mn = F("match_fog_t1"), F("match_noise_eq")
check("discussion fog fractions", "falls\nfrom $@\\%$ at $t = 1$ to $@\\%$ at $t = 2$",
      F("rec_fog_beer_lambert", "1.0"), F("rec_fog_beer_lambert", "2.0"))
check("discussion t_noise", "fog at $t = 1$ has the Bayes risk of additive noise at $@$, but fog\nat $t = 2$ has that of noise at $@$",
      F("fog_t1_tnoise"), F("fog_t2_tnoise"))
check("discussion matched", "noise at $t_{\\text{noise}} = @$ have\nconsistent oracles ($@$ and $@$) and similar frozen errors ($@$ and\n$@$), yet BN-adapt removes $@$ of the fog error against $@$ of the\nnoise error, and TENT recovers $@\\%$ against $@\\%$",
      F("fog_t1_tnoise"), mf["oracle"], mn["oracle"], mf["frozen"], mn["frozen"], mf["bn_removes"], mn["bn_removes"],
      mf["tent_rec"], mn["tent_rec"])
check("discussion horizons", "(the fog point is $@$ times its training range in\nequivalent-noise terms, the noise point $@$ times)", mf["horizon"], mn["horizon"])

# =========================================================================== limitations, conclusion
check("limitations clean error", "the other three-seed experiments used @ (clean error of the main run's CIFAR-10\noracles $\\approx @$)", mconst(r"^EPOCHS = (\d+)"), F("clean_oracle_mean"))
word("limitations: the caveats lifted, as the plan said", "so the caveats of 15 epochs and per-batch\naugmentation are lifted for the blur pair, as the run plan specified for this outcome",
     F("blur_joint_full", "outcome") == F("blur_joint_ps15", "outcome") == "replicates"
     and 'If the budget result is "replicates", the 15-epoch caveat is lifted for the blur pair.' in src("rules/2026-10-27_blur_full_budget.md")
     and "The augmentation result goes into the footnote" in src("rules/2026-10-27_blur_full_budget.md"))
check("conclusion ratio", "this hides a\n$@$-fold difference", F("blur_ratio_bn"))
word("rounding: certificates rounded down", "certified lower bounds are rounded down, also when quoted as the largest",
     "rnd=[None, None, \"down\"])" in src("paper/verify_claims.py"), cls="design")
# (review 26) rules/: the 27 October file has its dated OUTCOME section, the README lists it
_r27full = src("rules/2026-10-27_blur_full_budget.md")
_out27 = _r27full.split("## OUTCOME (31 October 2026; `python oct27/summarize.py`, details in `oct27/summary.json`)")
_js27o = json.load(open(os.path.join(ROOT, "oct27", "summary.json")))
word("rules: 27 October OUTCOME section, numbers from summary.json", "English translations in the code archive, \\texttt{rules/}",
     len(_out27) == 2 and all(f"{x:.2f}" in _out27[1] for x in (
         _js27o["budget_200"]["ratio_of_means"], _js27o["augmentation_ps15"]["ratio_of_means"], _js27o["budget_200"]["gap_ratio"],
         _js27o["budget_200"]["recovered_ratio"], *_js27o["budget_200"]["ratio_per_seed"], *_js27o["augmentation_ps15"]["ratio_per_seed"]))
     and "| `2026-10-27_blur_full_budget.md` | 27 October" in src("rules/README.md")
     and "made on 12 October 2026 after all runs" not in src("rules/README.md"), cls="design")
# =========================================================================== structure: references to log items

# =========================================================================== pre-specification table
design("prereg Wiener severities", "beats the oracle on deterministic blur at $t=@$ and $t=@$",
       *map(float, re.search(r"retrained oracle at blur t=([\d.]+) and t=([\d.]+)", src("PREREG_v3.md")).groups()))
design("prereg thresholds", "adaptation recovers $<@\\%$", 30 if "recovery < 30%" in src("PREREG_v4_fog_ablation.md") else -1)
design("prereg thresholds 2", "Diffusion regime recovery $>@\\%$", 50 if "recovery > 50%" in src("PREREG_v4_fog_ablation.md") else -1)
lam = sorted(float(k) for k in load("kaggle_dann_lambda_sweep/output_seed1/cifar10_c_results_dann_lambda_sweep_seed1.jsonl")[0]["err_dann"])
design("prereg lambda max", "(2) $\\lambda_{\\max}=@$ uniformly worst", max(lam))
word("largest lambda not uniformly worst (app)", "is not\nuniformly worst, contrary to the prediction", not F("lambda_largest_worst_everywhere"))
design("prereg TENT threshold", "beats BN-adapt by more than $@$ &", 0.01 if "by more than 0.01" in src("PREREG_v6_tent_hyperparams.md") else -1)
lr01 = [k for k in cfgs if "lr0.1_" in k]
lr01_worse = 0
for fam in sorted({r["family"] for r in SW}):
    held_rows = [r for r in SW if r["family"] == fam and not r.get("is_train_severity", False)]
    bn = sum(r["errs"]["bnadapt"] for r in held_rows) / len(held_rows)
    for c in lr01:
        lr01_worse += sum(r["errs"][c] for r in held_rows) / len(held_rows) > bn
check_pow("prereg lr 1e-1", "(2) Learning rate $@$ unstable", max(float(re.search(r"lr([\d.]+)_", c).group(1)) for c in cfgs), cls="design")
check("prereg 11 of 12", "Held (@ of @)", lr01_worse, len(lr01) * len({r["family"] for r in SW}))
word("prereg half", "below half of $\\Delta_{\\text{frozen}}$", "Delta_DANN(t) < 0.5 * Delta_frozen(t)" in src("PREREG_v5_dann_lambda.md"), cls="design")

# =========================================================================== appendix: sanity checks
check("extrapolation noise", "three\nlow severities ($t \\le 0.2$) and extrapolating to $t = 20$ reproduces $R^*(t)$\nwith a largest error of $@$", F("kt_noise_extrap_max"))
word("noise generator fit on t<=0.2", "($t \\le 0.2$) and extrapolating to $t = 20$",
     max(r["t"] for r in KT if r["is_train_severity"]) == 0.2 and max(r["t"] for r in KT) == 20.0)
check("fog generator", "from $@$ samples per low severity recovers $a = @$ (true $@$) and\n$\\sigma_{\\text{fog}} = @$ (true $@$)",
      KT_GEN["n_samples"], KT_GEN["a_hat"], 1.0 if "np.exp(-t)" in src("kill_test_fog.py") else -1,
      KT_GEN["fog_sigma_hat"], const("kill_test_fog.py", r"^FOG_SIGMA = ([\d.]+)"))
worst_fog = max(KF, key=lambda r: abs(r["extrapolation_error"]))
check("fog extrapolation", "largest extrapolation error is\n$@$ in magnitude, at $t = @$", abs(worst_fog["extrapolation_error"]), worst_fog["t"])
design("self-test tolerance", "matches the closed form to within the self-test's tolerance of $@$ at\nevery severity",
       const("kill_test.py", r"^SELF_TEST_TOL = ([\d.]+)") if const("kill_test.py", r"^SELF_TEST_TOL = ([\d.]+)") == KT_GEN["self_test_tol"] else -1)
check_sci("heat det composition", "composes to within $@$", HEATCOMP["det_max_abs"], rnd="up")
check_sci("heat var composition", "to a relative error of at most $@$", HEATCOMP["var_max_rel"], rnd="up")
pm2 = HEATCOMP["ps_median_two_vs_one"]
floor = HEATCOMP["ps_median_one_vs_one"]
check("heat power spectra", "difference over @ images is $@\\%$ and $@\\%$ at the two severities tested,\nagainst $@\\%$ between two independent one-step samples",
      HEATCOMP["n_images"], 100 * pm2["0.25+0.25"], 100 * pm2["0.5+0.5"], 100 * max(floor.values()))
word("heat floor same for both", "against $4.3\\%$", round(100 * min(floor.values()), 1) == round(100 * max(floor.values()), 1))
# generated-table captions
check("gen caption: noise oracle", "and the oracle is within $@$ of $R^*$ throughout", F("kt_noise_slack_max"), rnd="up")
design("gen caption: prior", "Unequal priors ($\\pi_0 = @$)", const("kill_test_asym.py", r"^PI0, PI1 = ([\d.]+),"))
check("gen caption: asym", "It does, to within $@$, and the oracle is within $@$ of $R^*$",
      F("kt_asym_predmiss_max"), F("kt_asym_slack_max"), rnd="up")
word("gen caption: fog limit", "$R^*(t) \\to 0.5$ as $t\\to\\infty$", abs([r for r in KF if r["t"] == 20.0][0]["r_star_closed"] - 0.5) < 1e-3)

# =========================================================================== appendix: adaptation settings
design("sweep grid", "(SGD and Adam, learning rates $10^{-4}$ to $10^{-1}$, one or four steps per\nbatch)",
       *([] if sorted({float(re.search(r"lr([\d.]+)_", c).group(1)) for c in cfgs}) == [1e-4, 1e-3, 1e-2, 1e-1]
         and {re.search(r"_s(\d)_", c).group(1) for c in cfgs} == {"1", "4"} and {c.split("_")[-1] for c in cfgs} == {"sgd", "adam"}
         else [float("nan")]))
SPANS.extend((m.start(), m.end(), "design") for m in re.finditer(re.escape(r"learning rates $10^{-4}$ to $10^{-1}$"), BODY))
design("sweep threshold", "beat BN-adapt by more than $@$ on average over held-out severities",
       0.01 if "by more than 0.01" in src("PREREG_v6_tent_hyperparams.md") else -1)
check("sweep noise spread", "agreed with BN-adapt to within $@$ at every held-out\nseverity in the SGD run (three seeds), and to within $@$ in the sweep's\nsingle seed",
      F("sgd_noise_spread_max"),
      max(abs(r["errs"]["bnadapt"] - r["errs"]["tent_lr0.001_s1_sgd"]) for r in SW
          if r["family"] == "gauss_noise" and not r.get("is_train_severity", False)), rnd="up")
def _sweep_gap(fam, cfg):
    held = [r for r in SW if r["family"] == fam and not r.get("is_train_severity", False)]
    return sum(r["errs"]["bnadapt"] - r["errs"][cfg] for r in held) / len(held)
check("sweep SGD larger step", "SGD at $10^{-2}$ reaches $@$ with one step and\n$@$ with four",
      _sweep_gap("gauss_noise", "tent_lr0.01_s1_sgd"), _sweep_gap("gauss_noise", "tent_lr0.01_s4_sgd"))
check_pow("sweep SGD larger step lr", "and SGD at $@$ reaches", 0.01, cls="design")
check("sweep adam vs sgd", "moves TENT from\n$@$ to $@$ ahead of BN-adapt under noise", sw["gauss_noise"]["gap_ours"], sw["gauss_noise"]["gap_adam"])
check_pow("sweep lr 0.1", "that $@$ would be unstable", 0.1, cls="design")
word("eleven of twelve", "eleven of the twelve $10^{-1}$\ncases are worse than BN-adapt", lr01_worse == 11 and len(lr01) * 3 == 12)
# (review 30) "Adam rerun: other families" and "Adam rerun: six of twelve" removed with their summary clause; the
# six severities are each stated in "The other three families follow noise" (checked below)
# round 21: "lr 0.1 worse than BN-adapt" and "lr 0.1 (main text)" left with the repeated sentence in
# Appendix G; the same count is checked by "eleven of twelve" below and "prereg 11 of 12" above
lr01_gaps = []
for fam in sorted({r["family"] for r in SW}):
    held_rows = [r for r in SW if r["family"] == fam and not r.get("is_train_severity", False)]
    bn = sum(r["errs"]["bnadapt"] for r in held_rows) / len(held_rows)
    lr01_gaps += [sum(r["errs"][c] for r in held_rows) / len(held_rows) - bn for c in lr01]
check("nine by more than", "worse than BN-adapt, nine by more than $@$", 0.13)
word("nine of them", "nine by more than $0.13$", sum(g > 0.13 for g in lr01_gaps) == 9)
cfgname = {"tent_lr0.01_s4_sgd": r"SGD, $10^{-2}$, 4 steps", "tent_lr0.01_s1_sgd": r"SGD, $10^{-2}$, 1 step"}
check_table("tab:sweep", [f"{name} & {_hu(sw[fam]['bn'], 4)} & {_hu(sw[fam]['ours'], 4)} & {_hu(sw[fam]['adam'], 4)} & "
                          f"{_hu(sw[fam]['best'], 4)} & {cfgname[sw[fam]['best_cfg']]} \\\\"
                          for fam, name in [("gauss_noise", "Gaussian noise"), ("gauss_blur", "Deterministic blur (control)"),
                                            ("fog_beer_lambert", "OU fog")]])
check_pow("sweep caption lr", "TENT at the SGD setting ($@$, one step)", const(BN_SCRIPT, r"^TENT_LR = ([\de.-]+)"), cls="design")
FX = {}
for s in (1, 2, 3):
    for r in load(f"kaggle_tent_fixed_s{s}/output/cifar10_c_results_tentfixed_seed{s}.jsonl"):
        FX.setdefault(r["t"], []).append(r)
def _signed_ms(vals, sign=True):
    m_ = sum(vals) / len(vals)
    return f"${_hu(m_, 3, sign)}{{\\pm}}{_hu((sum((v - m_) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5, 3)}$"


# the noise rows of the SGD-run table (review 25: it replaced the Adam table), rebuilt here from the SGD run's files
check_table("tab:sgd-all", [f"Gaussian noise & {t:.3f} & " + " & ".join(_signed_ms([R_[("gauss_noise", t)][s_][k] for s_ in (1, 2, 3)], k != "err_oracle") for k in
                            ("err_oracle", "delta_frozen", "delta_bnadapt", "delta_tent", "delta_eata"))
                            + (r" & $\dagger$ \\" if R_[("gauss_noise", t)][1]["is_train_severity"] else r" &  \\")
                            for t in sorted(t for f, t in R_ if f == "gauss_noise")])
# and the noise rows of the main table, Delta columns (DANN paired with the main run's same-seed oracle)
check_table("tab:app-cifar", [f"Gaussian noise & {t:.3f} & " + " & ".join(_signed_ms([R_M[("gauss_noise", t)][s_][k] for s_ in (1, 2, 3)], k != "err_oracle") for k in
                              ("err_oracle", "delta_frozen", "delta_bnadapt", "delta_tent", "delta_eata"))
                              + " & " + _signed_ms([DANN[("gauss_noise", t)][s_] - R_M[("gauss_noise", t)][s_]["err_oracle"] for s_ in (1, 2, 3)])
                              + (r" & $\dagger$ \\" if R_M[("gauss_noise", t)][1]["is_train_severity"] else r" &  \\")
                              for t in sorted(t for f, t in R_M if f == "gauss_noise")])

# =========================================================================== appendix: DANN
check("heat yardsticks (app)", "differs from the SGD run by up to $@$\nand $@$ with the two replicates, which differ by up to $@$",
      yk["s1"], yk["s1_rerun"], F("heat_tent_same_seed_max"), rnd="up")
design("lambda grid", "$\\lambda_{\\max} \\in \\{@, @, @, @\\}$", *lam)
lr_ = F("lambda_min_ratio")
check("lambda ratios", "is $@$, $@$, $@$ and\n$@$ at $t = 0.02, 0.05, 0.1, 0.2$", lr_["0.02"], lr_["0.05"], lr_["0.1"], lr_["0.2"])
tr = F("tent_sgd_ratio_noise")
check("TENT ratios", "against $@$ to\n$@$ for SGD TENT in the SGD run", min(tr.values()), max(tr.values()))
design("sweep frozen = lambda 0", "with $\\lambda = @$, one seed)", 0.0 if "lambda_max=0.0" in src("kaggle_dann_lambda_sweep/dann_lambda_sweep_kaggle.py") else -1)
word("rerun replicate is seed 1", "with seed 1 run twice",
     os.path.exists(os.path.join(ROOT, "kaggle_cifar10_c_blurheat/output_seed1_rerun/cifar10_c_results_blurheat_seed1.jsonl")))
word("lambda withdrawal condition", "at $t = 0.1$ or $0.2$. None did",
     all(lr_[t] > 0.5 for t in ("0.1", "0.2")))

# =========================================================================== appendix: CIFAR grids
grid_rows = []
for fam, name in [("gauss_noise", "Gaussian noise"), ("blur_heat", "Heat-equation blur"),
                  ("fog_beer_lambert", "Fog (Ornstein--Uhlenbeck)"), ("gauss_blur", "Deterministic blur (control)")]:
    ts = sorted(t for f, t in R_ if f == fam)
    tr_ = [t for t in ts if R_[(fam, t)][1]["is_train_severity"]]
    fmt = lambda xs: ", ".join(f"{x:g}" if x not in (1.0, 2.0, 4.0) or fam == "gauss_noise" else f"{x:.1f}" for x in xs)
    grid_rows.append(f"{name} & ${fmt(tr_)}$ & ${fmt(ts)}$ \\\\")
# the grids are read off the full CIFAR-10 table: one row per test severity, a dagger on the
# labelled training severities
_ct = open(os.path.join(HERE, "tables", "cifar_table.tex")).read().splitlines()
_grid_ok = True
for fam, name in [("gauss_noise", "Gaussian noise"), ("blur_heat", "Heat-equation blur"),
                  ("fog_beer_lambert", "OU fog"), ("gauss_blur", "Deterministic blur (control)")]:
    ts = sorted(t for f, t in R_ if f == fam)
    tr_ = [t for t in ts if R_[(fam, t)][1]["is_train_severity"]]
    rows_ = [l for l in _ct if l.startswith(name + " & ")]
    t_tab = [float(l.split("&")[1]) for l in rows_]
    d_tab = [float(l.split("&")[1]) for l in rows_ if "dagger" in l]
    _grid_ok &= t_tab == ts and d_tab == tr_
word("Table 16: DANN sees unlabelled test-severity images", "(each DANN model also sees unlabelled images at its target severity)",
     "Target (unlabeled): the same x_train_raw pool corrupted at the test" in src("kaggle_cifar10_c_dann/cifar10_c_dann_kaggle.py"), cls="design")
word("grids in the full table", "lists every $\\Delta_X(t)$ of the main run;", _grid_ok, cls="design")

# =========================================================================== theory and certified quantities
def mathcheck(label, template, condition):
    """A mathematical constant inside a formula, checked by computing it."""
    word(label, template, condition, cls="formula")


mathcheck("g(0) = 1", r"and $g(0) = 1$", abs(math.expm1(1e-12) / 1e-12 - 1) < 1e-9)
_h = lambda u: 1 / (1 - math.exp(-u)) - 1 / u
mathcheck("h limits", "with limits\n$0$ and $1$ at $\\mp\\infty$", _h(-60) < 0.02 and _h(60) > 0.98)
mathcheck("sinh inequality", r"$2|\sinh(u/2)| > |u|$",
          all(2 * abs(math.sinh(u / 2)) > abs(u) for u in [x / 7 for x in range(-200, 201) if x]))
mathcheck("unit cube", r"Call a risk profile $r \in [0,1]^P$ consistent", True)
ce = F("ce_synthetic")
CE_SRC = "certified_extrapolation.py"
design("synthetic sample size", "without labels\nfrom $@$ samples at each of $t = 0, 0.1, 0.2$", const(CE_SRC, r"^N_PER_T = (\d+)"))
design("synthetic joint level", "A bootstrap rectangle at joint\nlevel $@\\%$", 100 * (1 - const(CE_SRC, r"^ALPHA = ([\d.]+)")))
check("synthetic coverage", "Over $@$ replications the true\n$R^*(t)$ lies inside the bracket at all six held-out severities at once in $@$ of\nthem",
      ce["n_rep"], ce["fog_check"]["coverage_simultaneous"] * ce["n_rep"])
check("sanity cert summary", "a joint $@\\%$ bootstrap rectangle, the bracket contains\nthe true $R^*(t)$ at all six held-out severities in $@$ of $@$ runs",
      100 * (1 - const(CE_SRC, r"^ALPHA = ([\d.]+)")), ce["fog_check"]["coverage_simultaneous"] * ce["n_rep"], ce["n_rep"])
word("six held-out severities", "at all six held-out severities at once", len(ce["fog_check"]["test_ts"]) == 6)
check("synthetic slope", "grows by $@$ per unit of $t$ between $t = 10$ and $t = 20$", ce["fog_check"]["slope_last"])
word("synthetic slope equals 2(a_hi - a_lo)", "which is $2(a_{\\text{hi}} - a_{\\text{lo}})$ averaged over replications",
     round(ce["fog_check"]["slope_last"], 3) == round(ce["fog_check"]["two_mean_delta_a"], 3))
word("slope over 10..20", "between $t = 10$ and $t = 20$", ce["fog_check"]["test_ts"][-2:] == [10.0, 20.0])
check("analogue coverage", "the simultaneous coverage is $@\\%$ and $@\\%$",
      100 * ce["drift"]["coverage_simultaneous"], 100 * ce["diffusion"]["coverage_simultaneous"])
check("analogue slopes", "($@$ against\n$2(a_{\\text{hi}} - a_{\\text{lo}}) = @$, and $@$ against $@$)",
      ce["drift"]["slope_last"], ce["drift"]["two_mean_delta_a"], ce["diffusion"]["slope_last"], ce["diffusion"]["two_mean_delta_a"])
word("upper and lower end", "near the\nupper and the lower end of that range respectively",
     abs(ce["drift"]["slope_last"] / ce["drift"]["two_mean_delta_a"] - 1) < 0.1
     and abs(ce["diffusion"]["slope_last"] / ce["diffusion"]["two_mean_delta_a"] - 0.5) < 0.1)
cc_ = F("ce_cifar")
fm = cc_["fog_main"]
CEC = "certified_extrapolation_cifar.py"
design("cifar main regime", "For the main fog family\n($a = @$, $\\sigma_{\\text{fog}} = @$)",
       const(CEC, r'"fog_main": \(([\d.]+),'), const(CEC, r'"fog_main": \([\d.]+, ([\d.]+),'))
check("cifar estimates", "the estimates are $a = @$ (bootstrap\nrectangle $@$ to $@$) and $\\sigma_{\\text{fog}} = @$ ($@$ to\n$@$)",
      fm["a_hat"], *fm["a_rect"], fm["sigma_hat"], *fm["sigma_rect"])
check("cifar width growth", "its log-width grows from $@$ at $t = 0.5$ to\n$@$ at $t = 4$, by $@$ per unit of $t$ between $t = 2$ and $t = 4$, against\n$2(a_{\\text{hi}} - a_{\\text{lo}}) = @$",
      fm["points"]["0.5"]["log_width"], fm["points"]["4.0"]["log_width"], F("ce_cifar_main_slope"), F("ce_cifar_main_two_delta_a"))
dw = [p_["log_width"] for p_ in cc_["fog_drift"]["points"].values()]
check("drift widths", "with log-widths from $@$ to $@$", min(dw), max(dw))
word("drift widest", "The drift regime has the widest\nintervals",
     min(dw) > max(p_["log_width"] for r_ in ("fog_main", "fog_diffuse") for t_, p_ in cc_[r_]["points"].items() if float(t_) <= 3))
dr = cc_["fog_drift"]
word("mostly the scattering coefficient", "almost all from the\nscattering coefficient",
     2 * math.log(dr["sigma_rect"][1] / dr["sigma_rect"][0]) > 0.8 * min(dw))
_tr, _trs = F("ce_transfer"), F("sgd_ce_transfer")
check("transferred bounds", "this gives $R^* \\le @$ at fog $t = 0.5$ and $R^* \\le @$ at $t = 1$",
      _tr["0.5"]["certified_upper"], _tr["1.0"]["certified_upper"], rnd="up")
word("transferred bounds: the interval of the certified script", "this gives $R^* \\le",
     all(_tr[t]["noise_grid_point"] == fm["points"][t]["noise_grid_point"] for t in _tr), cls="design")
word("beyond the noise grid", "at\n$t = 2$ and $t = 4$ the interval lies beyond our noise grid",
     fm["points"]["2.0"]["certified_upper"] is None and fm["points"]["4.0"]["certified_upper"] is None)
check("fog oracle at those points", "the fog oracle's error ($@$ and $@$)", _tr["0.5"]["fog_oracle"], _tr["1.0"]["fog_oracle"])
word("no slack certified", "so they certify no slack in the fog\noracle (nor in the SGD run)",
     all(_x[t]["certified_upper"] > _x[t]["fog_oracle"] for _x in (_tr, _trs) for t in ("0.5", "1.0"))
     and fm["points"]["0.5"]["certified_slack_lower"] == 0 and fm["points"]["1.0"]["certified_slack_lower"] == 0)
cs = sorted(F("cert_control")["2.0"])
pos = F("cert_dissipative_positive")
_B = F("blur_factorial")
check("factorial t=2", "At $t = 2$, BN-adapt removes $@$\nof the frozen error with neither the noise nor the floor, $@$ with the\nfloor alone and $@$ with the noise alone",
      _B["blurfft_s0_a0@2.0"]["bn_removes"][0], _B["blurfft_s0_a01@2.0"]["bn_removes"][0], _B["blurfft_s15_a0@2.0"]["bn_removes"][0])
check("factorial: close to the SGD run", "close to the $@$ and $@$ of the\nSGD run", F("sgd_gauss_blur_t2_bn_removes"), F("sgd_blur_heat_t2_bn_removes"))
design("factorial: 2x2", "In a $@\\times@$ factorial on the periodic Fourier operator",
       *([2, 2] if len({k.split("@")[0] for k in F("blur_factorial")}) == 3 else [-1, -1]))
word("factorial: 2x2 cells, three run here", "(three cells\nrun here and the fourth, heat-equation blur itself, taken from the SGD run",
     sorted({k.split("@")[0] for k in _B}) == ["blurfft_s0_a0", "blurfft_s0_a01", "blurfft_s15_a0"] and HEAT_SIG == 15.0 and HEAT_AMIN == 0.1, cls="design")
word("factorial: three seeds per cell", "taken from the SGD run; three\nseeds;",
     all(_B[f"{f}@{t}"]["n"] == 3 for f in ("blurfft_s0_a0", "blurfft_s0_a01", "blurfft_s15_a0") for t in (0.25, 0.5, 1.0, 2.0)))
_main_ctl = {t: sum(v["err_frozen"] - v["err_bnadapt"] for v in R_[("gauss_blur", t)].values()) / 3 for t in (0.25, 0.5, 1.0, 2.0)}   # the SGD run's control
word("boundary and kernel nothing measurable at t>=1", "the boundary and the kernel\ntogether contribute nothing measurable",
     all(abs(_main_ctl[t] - _B[f"blurfft_s0_a0@{t}"]["bn_removes"][0]) < _B[f"blurfft_s0_a0@{t}"]["bn_removes"][1] for t in (1.0, 2.0)))
word("floor contributes little", "At $t \\ge 1$ the floor has little effect",
     all(0 <= _B[f"blurfft_s0_a0@{t}"]["bn_removes"][0] - _B[f"blurfft_s0_a01@{t}"]["bn_removes"][0] < 0.05 for t in (1.0, 2.0)))
check("reflect vs periodic small t", "than the periodic one\n($@$ against $@$ at $t = 0.5$)", _main_ctl[0.5], _B["blurfft_s0_a0@0.5"]["bn_removes"][0])
word("reflect leaves more at t<=0.5", "At $t \\le 0.5$, however, the reflect-padded\nblur leaves more", all(_main_ctl[t] > _B[f"blurfft_s0_a0@{t}"]["bn_removes"][0] for t in (0.25, 0.5)))


# =========================================================================== matched fog pairs (3 October runs)
_fj = sorted(F("fj_pairs"), key=lambda r: r["v"])
_fcp = sorted(F("fc_pairs"), key=lambda r: r["v"])
_jpos = [r for r in _fj if r["positive"]]
check("rules: 200-epoch rule after the 15-epoch result", "after the 15-epoch joint results (verified gaps at $@$ of $@$ pairs on CIFAR-10, $4$ of $4$ on CIFAR-100) were known", len(_jpos), len(_fj))
noted("rules: 200-epoch rule written after the 15-epoch results", "Before its run, after the 15-epoch joint results",
      "file times: the rule was written on 3 October at 17:30, the 15-epoch joint results came out at 10:07-10:46")
check("200-epoch run added after the 15-epoch result", "after the 15-epoch joint results (verified gaps at $@$ of $@$ pairs on\nCIFAR-10", len(_jpos), len(_fj))
check("separate models gap", "show a\nverified gap at all four pairs ($@$ to $@$; Table",
      min(r["matched"]["d_raw_mean"] for r in _fcp), max(r["matched"]["d_raw_mean"] for r in _fcp))
word("separate: all four, every seed", "verified gap at all four pairs", F("fc_matched_npos") == 4
     and all(min(r["matched"]["d_raw"]) > 0 for r in _fcp))
check("matched pair variances", "giving pairs at $v = @$, $@$, $@$ and $@$", *[r["v"] for r in _fcp])
check("separate: gap at the training point", "The gap appears even at $v = @$", _fcp[0]["v"])
word("separate: both members are training severities", "where both members are training severities, so extrapolation\ncannot explain it", _fcp[0]["v"] == min(r["v"] for r in _fcp))  # the training range ends at the first pair
check("clean model at chance (text)", "at chance at every pair ($@$ to $@$ error; it nominally\npasses at one pair", F("fc_clean_err_min"), F("fc_clean_err_max"))
word("clean model: nominal pass at one pair, both at chance", "nominally\npasses at one pair, with both members at chance",
     F("fc_clean_npos") == 1 and all(min(r["clean"]["err_drift"], r["clean"]["err_diffuse"]) > 0.85 for r in F("fc_pairs")))
# (review 30) "200-epoch run as main result fixed in advance" and "joint model added after earlier results,
# rules before their runs" (Section 5.4) removed with the Section 5.4 sentence; Appendix A and Table 8 keep the history
word("sampling floor: joint model, or the clean model for separate models", "measured with the joint model, or the clean-only model for\nseparate models",
     '("fog_drift", td, "clean", s)]["err_frozen_inv"]' in src("paper/facts.py") and 'jb[("fog_drift", td, s)]["err_frozen_inv"]' in src("paper/facts.py"), cls="design")
check("matched training range", "up to $v = @$ (drift severities up to\n$@$, diffusion up to $@$)", _fcp[0]["v"], _fcp[0]["t_drift"], _fcp[0]["t_diffuse"])
check("separate at training severities", "even at $v = 0.042$ ($@$\nagainst $@$)", _fcp[0]["matched"]["err_drift"], _fcp[0]["matched"]["err_diffuse"])
check("oracles agree", "oracles agree to within $@$ in\nseed means ($@$ in single seeds)", max(abs(r["oracle_diff"]) for r in _fcp), F("fc_oracle_diff_seed_max"), rnd="up")
_c1 = F("fc_clean_drift_t1")
check("clean model at chance (caption)", "is at chance, $@$ to $@$, at every point", F("fc_clean_err_min"), F("fc_clean_err_max"))
_rv = F("fc_4x")
check("4x reversal reappears", "the reversal reappears in all three seeds ($@$ against $@$)",
      _rv["drift_own"]["drift"], _rv["drift_own"]["diffuse"])
check("4x reversal disappears", "it\ndisappears in all three ($@$ against $@$)", _rv["drift_matched"]["drift"], _rv["drift_matched"]["diffuse"])
word("reappears 3/3, disappears 0/3", "reappears in all three seeds",
     _rv["drift_own"]["n_reversed"] == 3 and _rv["drift_matched"]["n_reversed"] == 0 and F("fc_seeds") == [1, 2, 3])
_drift_match = [round(math.log(1 + 2 * 1.0 * (0.2 ** 2 * math.expm1(2 * 0.05 * t) / (2 * 0.05)) / 0.05 ** 2) / 2, 2) for t in (0.5, 1.0)]
design("matched drift grid", "(severities $@$, $@$ and $@$)", 0, *_drift_match)
word("diffusion pair severities", r"$t \in \{1, 2, 4, 8\}$",
     sorted(r["t_diffuse"] for r in _fcp) == [1.0, 2.0, 4.0, 8.0], cls="design")
check("caption 4x", "The reversal at the $@\\times$ horizon is an extrapolation effect", abl["fog_drift@2.0"]["horizon"])
check("contribution blur ratio", "statistic re-estimation removes $@$ times\nas much error under deterministic blur as under heat-equation blur", F("blur_ratio_bn"))

# =========================================================================== joint model at the full budget
_ff = sorted(F("fjf_pairs"), key=lambda r: r["v"])
_ff100 = sorted(F("fjf100_pairs"), key=lambda r: r["v"])
_head = [r["d_raw_mean"] for r in _ff if r["v"] > 0.15]

design("full budget", "standard @ epochs with per-sample crop and flip", const("kaggle_oct3_runner/runner.py", r"^FULL_EPOCHS = (\d+)"))
design("short budget", "At @ epochs the\nzero-padded joint model has higher error overall", const("kaggle_oct3_runner/runner.py", r"^EPOCHS = (\d+)"))
check("full budget in range", "equally well within its training range, $@$ and $@$ at\n$v = @$", _ff[0]["err_drift"], _ff[0]["err_diffuse"], _ff[0]["v"])
check("15-epoch oracles loose at the training point", "better than the 15-epoch oracles ($@$ and $@$), which are therefore\nloose",
      _fcp[0]["oracle_drift"], _fcp[0]["oracle_diffuse"])
word("200-epoch model beats the 15-epoch oracles there", "at $v = 0.042$, better than the 15-epoch oracles",
     _ff[0]["err_drift"] < _fcp[0]["oracle_drift"] and _ff[0]["err_diffuse"] < _fcp[0]["oracle_diffuse"])
word("full budget: in range not positive", "it classifies the two\nmembers equally well within its training range", not _ff[0]["positive"] and abs(_ff[0]["d_raw_mean"]) < 0.005)
check("full budget gaps", "by $@$, $@$ and $@$ at $v = @$, $@$ and\n$@$. We call the last two",
      _ff[1]["d_raw_mean"], _ff[2]["d_raw_mean"], _ff[3]["d_raw_mean"], _ff[1]["v"], _ff[2]["v"], _ff[3]["v"])
# one statement covers the zero-padded and the reflect-padded joint models and the separate models
word("full budget: every seed", "Gaps below are seed means, positive\nin each seed unless stated;",
     F("fjf_pairs_npos") == 3 and all(min(r["d_raw"]) > 0 for r in _ff[1:]) and _every_seed
     and all(min(r["matched"]["d_raw"]) > 0 for r in _fcp))
word("15 epochs worse everywhere", "zero-padded joint model has higher error overall",
     all(a["err_drift"] > b["err_drift"] and a["err_diffuse"] > b["err_diffuse"] for a, b in zip(_fj, _ff)))
check("15 epochs outer gaps", "the\ngaps at the two most extrapolated pairs are larger, $@$ and $@$", _fj[2]["d_raw_mean"], _fj[3]["d_raw_mean"])
word("15 epochs: sign changes at 0.089", "at $v = 0.089$ the sign changes across seeds", min(_fj[1]["d_raw"]) < 0 < max(_fj[1]["d_raw"]))
word("shrinks and persists", "The\nstandard budget shrinks the effect but keeps it",
     all(b["d_raw_mean"] < a["d_raw_mean"] and b["positive"] for a, b in zip(_fj[2:], _ff[2:])))
check("c100 full gaps", "At 200 epochs the gaps beyond the\ntraining range are $@$, $@$ and $@$", *[r["d_raw_mean"] for r in _ff100[1:]])
word("c100 full every seed", "again in every seed", F("fjf100_pairs_npos") == 3 and all(min(r["d_raw"]) > 0 for r in _ff100[1:]))
check("c100 full in range", "the gap\nwithin it ($@$) no longer exceeds the sampling floor in every seed", _ff100[0]["d_raw_mean"])
word("c100 full in range not positive", "no longer exceeds the sampling floor in every seed", not _ff100[0]["positive"])
design("limitations full budget", "single-model blur pair used @ epochs", const("kaggle_oct3_runner/runner.py", r"^FULL_EPOCHS = (\d+)"))

# =========================================================================== certified slack, contrast and adaptation (joint model)
_ff = sorted(F("fjf_pairs"), key=lambda r: r["v"])
_head = [r["d_raw_mean"] for r in _ff if r["v"] > 0.15]
_wl2 = F("wiener_lfl")["2.0"]["cert_slack"]
check("limitations: slack ranges", "certified lower bounds for stored data, up to\n$@$ per certificate in fog and noise, $@$ for the reflect-padded blur and $@$ for the periodic one", F("cert_all_max"),
      max(F("control_witness200")["cert"]), max(WL["2.0"]["cert_slack_joint"]), rnd="down")
# (final audit) the fog and noise bound is the same in both runs
word("limitations: fog and noise bound holds in both runs", "per certificate in fog and noise",
     abs(F("cert_all_max") - F("sgd_cert_all_max")) < 5e-4)
_f100 = {f"{q['v']:.3f}": q for q in F("fjf100_pairs")}
# round 21: the CIFAR-100 sentence left the abstract for length and now closes the contributions' fog item
word("contributions: both comparisons replicate on CIFAR-100", "The fog gap and blur ratio hold in direction on\nCIFAR-100;",
     F("c100_blur_ratio_bn") > 2 and all(_f100[k]["positive"] and min(_f100[k]["d_raw"]) > 0 for k in _outer2))
check("sqrt(d) for CIFAR", "about $@$ for $@\\times@$ colour images", math.sqrt(3 * 32 * 32), 32, 32)
check("bootstrap level", "has asymptotic, not exact, probability $@\\%$", 100 * (1 - const("certified_extrapolation.py", r"^ALPHA = ([\d.]+)")))
check("cifar coverage", "contains the true value at every held-out\nseverity, $@$ in all", F("ce_cifar_points"))
word("cifar all covered", "contains the true value at every held-out", F("ce_cifar_covered") == F("ce_cifar_points"))
word("three regimes, three events", "Each regime has one rectangle, so these are three\nevents, not ten", len([k for k in ("fog_main", "fog_drift", "fog_diffuse") if k in F("ce_cifar")]) == 3)
word("same images for every regime", "the three regimes corrupt the same\ntraining images",
     "fog(x_all[i * n:(i + 1) * n]" in src("certified_extrapolation_cifar.py") and src("certified_extrapolation_cifar.py").count("x_all = ") == 2, cls="design")
cs = sorted(F("cert_control")["2.0"])
pos = F("cert_dissipative_positive")
check("noise oracles alone", "With only 15-epoch noise oracles as witnesses, $@$ of $@$ fog oracles (per\nregime, severity and seed) are certified at the $@\\%$ level, against $@$ expected by\nchance ($@$ with the SGD run); were the $@$ independent, $@$ or more would arise by\nchance with probability $@$",
      len(pos), F("cert_dissipative_n"), 5, F("cert_dissipative_expected_by_chance"), len(F("sgd_cert_dissipative_positive")),
      F("cert_dissipative_n"), len(pos), F("cert_dissipative_tail"))
check("all witnesses", "slack is certified for $@$ runs\nat $@$ points, by up to $@$, each certificate at its own level, not jointly", F("cert_all_pos"), F("cert_all_points_pos"), F("cert_all_max"), rnd=[None, None, "down"])
check("all witnesses: distinct points", "The $@$ fog and noise oracle runs cover $@$ distinct (family, severity, seed)\npoints, $@$ trained twice",
      F("cert_all_n"), F("cert_all_points"), F("cert_all_n") - F("cert_all_points"))
check("all witnesses: expected by chance", "so in expectation at most about $@$ of the $@$ would\narise by chance", F("cert_all_expected"), F("cert_all_n"))
word("all witnesses: margins as in facts.py", "Each\nwitness's margin is Bonferroni-corrected over all $420$ bounds and each oracle's own\nmargin is one-sided at the $5\\%$ level",
     "_zK = _norm.ppf(1 - 0.05 / len(_wit))" in src("paper/facts.py") and "slack=e - _z1 * _se(e) - u" in src("paper/facts.py")
     and 'F[p + "cert_all_expected"] = 0.05 * len(cert_all)' in src("paper/facts.py"), cls="design")
check("all witnesses: K", "Section~\\ref{sec:fog-ablation}, $@$\nclassifier--severity bounds in all", F("cert_all_K"))
check("all witnesses: K margins", "Bonferroni-corrected over all $@$ bounds", F("cert_all_K"))
word("all witnesses: which classifiers", "witnesses are the oracles and frozen models of the main run and the fog ablation and\nthe joint, separate and clean-only models",
     all(x in src("paper/facts.py") for x in ('("joint15", ', "for r in FC:", '/frozen", "witness"', '("joint200_std", ', 'for (f, t), rs in A.items():'))
     and "dann" not in src("paper/facts.py")[src("paper/facts.py").index("_pts = []"):src("paper/facts.py").index("_wit = [")].lower(), cls="design")
_pool = src("paper/facts.py")[src("paper/facts.py").index("_pts = []"):src("paper/facts.py").index("_wit = [")].lower()
word("all witnesses: what is excluded", "DANN, other runs of the main families (the SGD run among them) and batch-dependent test-time methods are\nnot used",
     "dann" not in _pool and "tent" not in _pool and "eata" not in _pool and "bnadapt" not in _pool.replace("_", "")
     and '_cert_all(R, "")' in src("paper/facts.py"), cls="design")
check("all witnesses with the SGD run", "With the SGD run in place of the main run, $@$ runs at $@$\npoints are certified, by up to $@$.",
      F("sgd_cert_all_pos"), F("sgd_cert_all_points_pos"), F("sgd_cert_all_max"), rnd=[None, None, "down"])
word("all witnesses with the SGD run: the same pool otherwise", "With the SGD run in place of the main run,",
     F("sgd_cert_all_n") == F("cert_all_n") and F("sgd_cert_all_K") == F("cert_all_K") and '_cert_all(R_SGD, "sgd_")' in src("paper/facts.py"))
# round 20: the certified-interval paragraph left Section 5.5 (Appendix C gives it in full, with
# its own checks); removed: "main fog family: log-width near the upper rate", "three rectangles, one per regime"
check("Section 5.5: the 43 certificates", "gives the witnesses behind the $@$ certificates", F("cert_all_pos"))
check("other certificates", "The other $@$ use\n15-epoch oracles at the same $v$ (with the SGD run, $@$: $@$ at the same $v$, $@$ at a larger $v$)",
      F("cert_all_by_15epoch"), F("sgd_cert_all_by_15epoch"), F("sgd_cert_15epoch_same_v"), F("sgd_cert_15epoch_larger_v"))
word("other certificates: all at the same v", "15-epoch oracles at the same $v$ (with",
     F("cert_15epoch_same_v") == F("cert_all_by_15epoch") and F("cert_15epoch_larger_v") == 0)
word("other certificates are oracles", "use\n15-epoch oracles",
     all(w.count("/") == 1 and not w.startswith("joint") for w in F("cert_all_by_witness") if not w.startswith("joint200")))
word("one witness trained for 200 epochs", "Witness classifiers built on Wiener\ndeconvolution and 200-epoch models certify such bounds", F("cert_all_by_joint200") > 0)
word("the witness is the standardized-input model", "The per-image-standardized 200-epoch joint model is the witness",
     F("cert_joint200_witness_models") == ["joint200_std"] == F("cert_fc_042_witness_models"))
check("joint200 as witness", "is the witness in $@$ of the $@$\ncertificates, and at its training point $v = @$ it certifies that the\n15-epoch oracle recipe costs at least $@$ to $@$",
      F("cert_all_by_joint200"), F("cert_all_pos"), sorted(F("fc_pairs"), key=lambda r: r["v"])[0]["v"], F("cert_fc_042_min"), F("cert_fc_042_max"),
      rnd=[None, None, None, "down", "down"])
_mc = F("matched_contrast")
_ktr = F("joint_train_contrasts")
_rv = F("matched_rawvar_ratio")
_out = ("0.089", "0.197", "0.490")
check("joint training contrasts", "The joint model was trained at\ncontrasts $@$, $@$, $@$, $@$ and $@$", *_ktr)
word("five contrasts", "The joint model was trained at\ncontrasts", len(_ktr) == 5)
check("drift member contrasts", "Its held-out drift members have\ncontrast $@$ to $@$, below all of them",
      _mc["0.089"]["drift"], _mc["0.490"]["drift"])
word("drift below all, raw noise in range", "below all of them, with raw noise variance inside the\ntrained range",
     all(_mc[k]["drift"] < min(_ktr) and _rv[k]["drift"] <= 1 for k in _out))
check("unseen contrast interval", "inside\nthe unvisited interval $(@, @)$", *F("joint_train_contrast_gap"))
word("diffusion members in the unseen interval", "inside\nthe unvisited interval",
     all(F("joint_train_contrast_gap")[0] < _mc[k]["diffuse"] < F("joint_train_contrast_gap")[1] for k in _out))
check("diffusion members: contrast and raw noise", "Its held-out diffusion members have contrast $@$ to $@$, inside\nthe unvisited interval $(0.24, 0.95)$, with raw noise variance $@$ to $@$ times\nthe largest trained",
      _mc["0.089"]["diffuse"], _mc["0.490"]["diffuse"], _rv["0.089"]["diffuse"], _rv["0.490"]["diffuse"])
# Section 5.4 states both sides of where the members leave the training data (review 18)
word("5.4: drift contrast below all trained", "the drift members' contrast lies below all training contrasts",
     all(_mc[k]["drift"] < min(_ktr) for k in _out))
check("5.4: diffusion raw noise above all trained", "the\ndiffusion members' raw noise variance above all trained ($@$ to $@$ times",
      _rv["0.089"]["diffuse"], _rv["0.490"]["diffuse"])
word("5.4: diffusion raw noise above all trained (condition)", "raw noise variance above all trained", all(_rv[k]["diffuse"] > 1 for k in _out))
word("errs more on the contrast-extrapolating member", "the model errs more on the one whose contrast lies below all its\ntraining contrasts",
     all(r["d_raw_mean"] > 0 for r in _ff[1:]))
_sc = F("separate_train_contrasts")
check("separate training contrasts", "($@$, $@$ and $@$ for drift, $@$ to $@$ for diffusion)",
      *sorted(_sc["drift_matched"], reverse=True), max(_sc["diffuse_own"]), min(_sc["diffuse_own"]))
_ad = F("fjf_adapt")
word("TENT in that run used Adam", "with TENT (Adam; Table~\\ref{tab:budget})",
     "torch.optim.Adam(params, lr=TENT_LR)" in src("kaggle_oct3_runner/runner.py"), cls="design")
_ad0 = sorted(F("fjf_adapt"), key=lambda q: q["v"])[0]
word("adaptation creates a gap inside the range", "adaptation creates a gap where the\nfrozen model has none",
     abs(_V0["0.042"]["d_raw_mean"]) < 0.005 and not _V0["0.042"]["positive"] and _ad0["bn_gap"] > 0.05)
word("inside the range: frozen gap changes sign across seeds", "$0.003$ frozen (not of one sign across seeds)",
     min(_V0["0.042"]["d_raw"]) < 0 < max(_V0["0.042"]["d_raw"]))
check("inside the range: frozen and BN-adapt", "frozen model has none: at $v = @$ it is $@$ frozen (not of one sign across seeds) but\n$@$ after", _ff[0]["v"], _V0["0.042"]["d_raw_mean"], _ad0["bn_gap"])
check("adaptation gaps", "Over the four pairs it is $@$ to $@$ with BN-adapt and $@$ to\n$@$ with TENT",
      min(r["bn_gap"] for r in _ad), max(r["bn_gap"] for r in _ad), min(r["tent_gap"] for r in _ad), max(r["tent_gap"] for r in _ad))
_pp = sorted(F("fjf_pairs"), key=lambda r: r["v"])
_raised = [ad["bn_drift"] > ad["frozen_drift"] and ad["bn_drift"] - ad["bn_gap"] > pr["err_diffuse"] for ad, pr in zip(_ad, _pp)]
_lowered = [ad["bn_drift"] < ad["frozen_drift"] and ad["bn_drift"] - ad["bn_gap"] < pr["err_diffuse"] for ad, pr in zip(_ad, _pp)]
# the decision-rule table
_fj15 = sorted(F("fj_pairs"), key=lambda r: r["v"]); _fj100 = sorted(F("fj100_pairs"), key=lambda r: r["v"])
word("limitations: in-range gap pattern", "the verified gap appears only beyond the training range (inside\nit for the 15-epoch separate models and the 15-epoch CIFAR-100 joint model)",
     not _fj15[0]["positive"] and not sorted(F("fjf_pairs"), key=lambda r: r["v"])[0]["positive"]
     and not sorted(F("fjf100_pairs"), key=lambda r: r["v"])[0]["positive"] and _fj100[0]["positive"]
     and all(r["positive"] for r in sorted(F("fjf_pairs"), key=lambda r: r["v"])[1:] if r["v"] > 0.1) and F("fc_matched_npos") == 4)
check("rules: clean nominal", "Clean-only model: nominally passes at $@$ of $@$ pairs", F("fc_clean_npos"), len(F("fc_pairs")))
check("rules: separate", "Separate models: $@$ of $@$ \\\\", F("fc_matched_npos"), len(F("fc_pairs")))
check("rules: joint 15", "$@$ of $@$ pairs on CIFAR-10, $@$ of $@$ on CIFAR-100", F("fj_pairs_npos"), len(_fj15), F("fj100_pairs_npos"), len(_fj100))
check("rules: joint 200", "$@$ of $@$ pairs on CIFAR-10 and on CIFAR-100", F("fjf_pairs_npos"), len(_ff))
word("rules: joint 200 same on CIFAR-100", "pairs on CIFAR-10 and on CIFAR-100", F("fjf_pairs_npos") == F("fjf100_pairs_npos"))
_c100p = F("c100_fc_pairs")
check("rules: c100 separate", "CIFAR-100 separate models: $@$ of $@$", sum(len(r["d_raw"]) == 3 and min(r["d_raw"]) > 0 for r in _c100p), len(_c100p))
word("rules: TIN same sign", "same sign at every pair", all(r["d_raw_mean"] > 0 for r in F("tin_fc_pairs")))

# =========================================================================== scale (CIFAR-100, Tiny-ImageNet)
_TIN = "kaggle_tinyimagenet/tin_kaggle.py"
design("TIN subset", "Tiny-ImageNet ($@$ training and $@$\ntest images at $@\\times@$, one seed,",
       const(_TIN, r"^N_TRAIN_IMG = (\d+)"), const(_TIN, r"^N_TEST_IMG = (\d+)"), const(_TIN, r"^IMG_SIZE = (\d+)"), const(_TIN, r"^IMG_SIZE = (\d+)"))
word("TIN 100 classes", "on 100 classes of Tiny-ImageNet", const(_TIN, r"^N_CLASSES = (\d+)") == 100, cls="design")
word("TIN float64 guard", "with normalization statistics\naccumulated in \\texttt{float64}",
     "assert np.all((NORM_MEAN > 0.3)" in src(_TIN) and 'dtype=np.float64' in src(_TIN), cls="design")
_j100 = sorted(F("fj100_pairs"), key=lambda r: r["v"])
word("c100 joint all four, every seed", "the joint model errs more on the lower-contrast drift member at all four pairs in every seed",
     len(_j100) == 4 and all(len(r["d_raw"]) == 3 and min(r["d_raw"]) > 0 for r in _j100) and F("fj100_pairs_npos") == 4)
check("c100 joint gaps", "by $@$ inside the training range and by $@$, $@$ and $@$\nat the three outer pairs", *[r["d_raw_mean"] for r in _j100])
word("c100 joint: the last near chance", "(the last near chance)", _j100[3]["err_drift"] > 0.99 - 0.05)
_c100 = sorted(F("c100_fc_pairs"), key=lambda r: r["v"])
check("c100 separate gaps", "15-epoch models matched in $v$ show verified gaps of $@$ to $@$ at all four\npairs in every seed",
      min(r["d_raw_mean"] for r in _c100), max(r["d_raw_mean"] for r in _c100))
word("c100 separate every seed", "pairs in every seed, and their oracles agree", len(_c100) == 4 and all(min(r["d_raw"]) > 0 for r in _c100))
check("c100 oracles agree", "their oracles agree within $@$ in three-seed means ($@$ in single seeds)", max(abs(r["oracle_diff"]) for r in _c100), max(r["oracle_diff_seed_max"] for r in _c100), rnd="up")
_tin = sorted(F("tin_fc_pairs"), key=lambda r: r["v"])
_tin_chance = abs(_tin[-1]["v"] - 0.490) < 1e-3 and min(_tin[-1]["err_drift"], _tin[-1]["err_diffuse"]) > 0.95  # 100 classes: chance 0.99
check("tin separate gaps", "separate models err\n$@$ and $@$ more on the drift member at $v = @$ and $@$",
      _tin[0]["d_raw_mean"], _tin[1]["d_raw_mean"], _tin[0]["v"], _tin[1]["v"])
check("tin oracles", "with\noracles within $@$ there", max(abs(_tin[0]["oracle_diff"]), abs(_tin[1]["oracle_diff"])), rnd="up")
check("tin last pair", "near chance at $v = @$ ($@$, $@$)", _tin[2]["v"], _tin[2]["err_drift"], _tin[2]["err_diffuse"])
word("limitations: the single-seed experiments", "(one in the first Wiener test, both sweeps and\nTiny-ImageNet)",
     len(glob.glob(os.path.join(ROOT, "kaggle_tent_lrsweep", "output_seed*"))) == 1
     and len(glob.glob(os.path.join(ROOT, "kaggle_dann_lambda_sweep", "output_seed*"))) == 1
     and len(glob.glob(os.path.join(ROOT, "kaggle_wiener_fixed", "output*"))) == 1 and all(r["seeds"] == [1] for r in _tin))
word("tin one seed", "one seed, near chance at $v = 0.490$)", _tin_chance and all(r["seeds"] == [1] for r in _tin))
# 0.05 is the stated tolerance, not a rounded measurement (the largest distance from chance is
# about 0.04); the check only covers the token, and the word check below tests it against the data
check("clean within 0.05 of chance", "clean-only models are within $@$ of chance at every pair", 0.05)
word("clean near chance both datasets", "On both data\nsets, clean-only models are within",
     F("c100_clean_err_min") > 0.99 - 0.05 and F("tin_clean_err_min") > 0.99 - 0.05)
_ta = F("tin_adam")
check("tin noise gaps", "$\\Delta_{\\text{frozen}}$ is $@$, $@$ and $@$ at $t = 0.05, 0.1, 0.2$",
      _ta["0.05"]["delta_frozen"], _ta["0.1"]["delta_frozen"], _ta["0.2"]["delta_frozen"])
check("tin noise TENT vs BN", "Adam TENT beats\nBN-adapt by $@$, $@$ and $@$, as on CIFAR-10",
      *[_ta[t]["err_bnadapt"] - _ta[t]["err_tent"] for t in ("0.05", "0.1", "0.2")])


check("scale caption: omitted pair", "omits the pair at $v = @$", sorted(F("fc_pairs"), key=lambda r: r["v"])[0]["v"])
import glob as _g
_tinrows = [json.loads(l) for p_ in _g.glob(os.path.join(ROOT, "oct3/tin*/output/*.jsonl")) for l in open(p_)]
_tin_models = {r.get("model") for r in _tinrows if r["family"].startswith("fog")}
_tin_fams = {r["family"] for r in _tinrows}
word("TIN omits the first pair", "the Tiny-ImageNet run has no joint model and omits the pair",
     len(F("tin_fc_pairs")) == 3 and min(r["v"] for r in F("tin_fc_pairs")) > 0.05 and "joint" not in _tin_models)
word("TIN: only separate-model fog pairs and noise", "On Tiny-ImageNet, separate models err",
     _tin_models == {"clean", "diffuse_own", "drift_matched"} and _tin_fams == {"fog_drift", "fog_diffuse", "gauss_noise"})

_cb = F("c100_blur")
_ga, _gb = _cb["gauss_blur@2.0"], _cb["blurfft_s15_a01@2.0"]
_gapa, _gapb = _ga["frozen"][0] - _ga["oracle"][0], _gb["frozen"][0] - _gb["oracle"][0]
check("c100 blur pair", "the blurs leave their frozen models at $@$ and\n$@$ error, and BN-adapt removes $@$ and $@$, a $@$-fold ratio, or\n$@\\%$ and $@\\%$ of the gap to the oracles (oracle errors $@$, $@$)",
      _ga["frozen"][0], _gb["frozen"][0], _ga["bn_removes"][0], _gb["bn_removes"][0], F("c100_blur_ratio_bn"),
      100 * _ga["bn_removes"][0] / _gapa, 100 * _gb["bn_removes"][0] / _gapb, _ga["oracle"][0], _gb["oracle"][0])
word("c100 blur three seeds", "Both comparisons hold in direction on CIFAR-100 (blur pair:\nOnline Appendix~\\ref{app:dann}), and the fog gap also in separate\n15-epoch models",
     all(v["n"] == 3 for v in _cb.values()) and all(len(r["d_raw"]) == 3 for r in _j100))
# =========================================================================== pretrained ImageNet models and the single-model blur pair (21 October)
_IMS = "kaggle_imnet_fog/imnet_fog.py"
_SUMM = os.path.join(ROOT, "oct21", "summarize.py")
# the facts reimplement oct21/summarize.py (the pre-specified rule as run); compare every field
try:
    import importlib.util as _ilu
    _sp = _ilu.spec_from_file_location("oct21_summarize", _SUMM)
    _sm = _ilu.module_from_spec(_sp)
    sys.dont_write_bytecode = True    # no __pycache__ (with a home-directory path) inside the archive
    _sp.loader.exec_module(_sm)

    def _same(a, b):
        if isinstance(a, float) or isinstance(b, float):
            return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
        return a == b
    _diff = []
    for _run in ("first", "r2"):
        for _m, _r in _sm.imnet(_run).items():
            _f = F(f"imnet_{_run}", _m)
            _diff += [(_run, _m, k) for k in ("clean", "clean_bnadapt") if not _same(_r[k], _f[k])]
            _diff += [(_run, _m, p["v"], k) for p, q in zip(_r["pairs"], _f["pairs"])
                      for k in ("v", "err_drift", "err_diffuse", "gap", "sd", "floor", "informative", "verified",
                                "positive", "negative", "bn_gap") if not _same(p[k], q[k])]
    _dec = _sm.decide(_sm.imnet("first"))
    _diff += [k for k, a, b in (("H1", _dec["H1"], F("imnet_H1")), ("H2", _dec["H2"], F("imnet_H2")),
                                ("outcome", _dec["outcome"], F("imnet_outcome")),
                                ("negative", _dec["negative_verified"], F("imnet_negative"))) if not _same(a, b)]
    _bjs = _sm.blur_joint()
    _diff += [k for k in ("ratio_of_means", "outcome", "frozen_det", "frozen_heat", "oracle_det", "oracle_heat",
                          "gap_ratio", "recovered_det", "recovered_heat", "recovered_ratio")
              if not _same(_bjs[k], F("blur_joint", k))]
    _diff += ["ratio_per_seed"] * (not all(_same(a, b) for a, b in zip(_bjs["ratio_per_seed"], F("blur_joint", "ratio_per_seed"))))
    if _diff:
        FAILS.append(f"facts.py and oct21/summarize.py disagree: {_diff[:5]}")
    else:
        PASSES += 1
except Exception as _e:  # the comparison itself must run
    FAILS.append(f"oct21/summarize.py comparison failed: {_e!r}")

# (review 25) the 27 October reruns: facts.py computes them from oct27/*/output; they must agree with
# oct27/summarize.py run on the same files and with its stored oct27/summary.json, field by field, to 1e-9
try:
    _sp27 = _ilu.spec_from_file_location("oct27_summarize", os.path.join(ROOT, "oct27", "summarize.py"))
    _sm27 = _ilu.module_from_spec(_sp27)
    _sp27.loader.exec_module(_sm27)
    _run27 = dict(budget_200=_sm27.summarize(_sm27.rows("blur-full-s*/output/*.jsonl"),
                                             _sm27.rows("blur-oracle-det-s*/output/*.jsonl") + _sm27.rows("blur-oracle-heat-s*/output/*.jsonl")),
                  augmentation_ps15=_sm27.summarize(_sm27.rows("blur-ps15-s*/output/*.jsonl"), _sm27.rows("blur-ps15-s*/output/*.jsonl")))
    _js27 = json.load(open(os.path.join(ROOT, "oct27", "summary.json")))

    def _near(a, b):
        if isinstance(a, list):
            return isinstance(b, list) and len(a) == len(b) and all(_near(x, y) for x, y in zip(a, b))
        if isinstance(a, (int, float)) and not isinstance(a, bool):
            return abs(a - b) <= 1e-9
        return a == b
    _d27 = [(src_, key, k) for src_, d27 in (("run", _run27), ("json", _js27)) for key, fk in (("budget_200", "blur_joint_full"), ("augmentation_ps15", "blur_joint_ps15"))
            for k, v in d27[key].items() if not _near(v, F(fk, k))]
    _src27 = src("paper/facts.py")
    if _d27 or "summary.json" in _src27 or not all(x in _src27 for x in (
            '_rows_of("oct27/blur-full-s*/output/*.jsonl")', '_rows_of("oct27/blur-ps15-s*/output/*.jsonl")',
            '_rows_of("oct27/blur-oracle-det-s*/output/*.jsonl")', '_rows_of("oct27/blur-oracle-heat-s*/output/*.jsonl")')):
        FAILS.append(f"facts.py and oct27/summarize.py disagree, or facts.py reads the summary: {_d27[:5]}")
    else:
        PASSES += 1
except Exception as _e:
    FAILS.append(f"oct27/summarize.py comparison failed: {_e!r}")

_IMF, _IMR = F("imnet_first"), F("imnet_r2")
_IMBN, _IMLN = ["resnet50_v1", "resnet50_v2", "efficientnet_b0"], ["vit_b_16", "convnext_tiny", "swin_t"]
IM_ORDER = _IMBN + _IMLN
_IMV_ALL = [p["v"] for p in _IMF["resnet50_v1"]["pairs"]]
_imv = sorted({p["v"] for m_ in _IMF for p in _IMF[m_]["pairs"]})
_npi, _ninf = F("imnet_npos"), F("imnet_n_informative")
_neg = F("imnet_negative")
_g42 = F("imnet_gap_042")
_im_src = src(_IMS)
# pretrained torchvision weights, evaluated only (no optimizer, no fog in any training)
_never_fog = "IMAGENET1K_V1" in _im_src and "optim" not in _im_src and "backward" not in _im_src
_im_all_show = all(_npi[m_] >= 2 for m_ in _IMBN + _IMLN) and len(_IMF) == 6
_im_bn_ln = {m_: k for m_, (_, _, k) in eval(re.search(r"(?ms)^MODELS = (\{.*?^\})", _im_src).group(1)).items()}
word("ImageNet: six models, three of each normalization",
     "six torchvision classifiers, three with batch normalization (ResNet-50 with V1 and V2\nweights, EfficientNet-B0) and three with layer normalization (ViT-B/16, ConvNeXt-T,\nSwin-T)",
     [m_ for m_ in _im_bn_ln if _im_bn_ln[m_] == "bn"] == _IMBN and sorted(m_ for m_ in _im_bn_ln if _im_bn_ln[m_] == "ln") == sorted(_IMLN)
     and set(_IMF) == set(_IMBN + _IMLN), cls="design")
word("ImageNet: frozen, ten images per class, three seeds",
     "were evaluated frozen on ten ImageNet validation images per class\nunder both fog regimes",
     const(_IMS, r"^PER_CLASS = (\d+)") == 10 and _never_fog and all(_IMF[m_]["seeds"] == [1, 2, 3] for m_ in _IMF),
     cls="design")
design("ImageNet: v range", "at six matched $v$ from\n$@$ to $@$ (Table", _imv[0], _imv[-1])
_pub = F("imnet_clean_above_published")
check("ImageNet table: clean errors above the published ones", "their clean errors are $@$ to $@$ above the published ones", min(_pub.values()), max(_pub.values()))
design("ImageNet table: one preprocessing", "All six use one preprocessing (short side $@$, centre crop $@$)",
       256 if "T.Resize(256, antialias=True), T.CenterCrop(224)" in _im_src else -1, 224 if "T.CenterCrop(224)" in _im_src else -1)
noted("ImageNet: recipes with contrast augmentation", "None was trained on fog, though most\nrecipes include contrast augmentation",
      "torchvision references/classification/README.md: ResNet-50 V2, ConvNeXt-T and Swin-T use TrivialAugmentWide, ViT-B/16 "
      "RandAugment (both include Contrast and Brightness); EfficientNet-B0 weights ported from timm; ResNet-50 V1: crop and flip only")
word("ImageNet: the rule with noise seeds and informative pairs", "its three seeds are noise draws for one fixed model, so\nverification holds only against the noise draw",
     all(_IMF[m_]["seeds"] == [1, 2, 3] for m_ in _IMF) and "for s in seeds" in src("oct21/summarize.py"))
design("ImageNet: informative thresholds (text)", "with both members below $@$ error and more than $@$ above the clean error",
       0.95 if "e < 0.95" in src("oct21/summarize.py") else -1, 0.01 if 'clean["err"] + 0.01' in src("oct21/summarize.py") else -1)
word("ImageNet: six v, three noise seeds", "at six matched $v$ from",
     len(_imv) == 6 and _imv == eval(re.search(r"^V_GRID = (\[.*\])", _im_src, re.M).group(1))
     and eval(re.search(r"^NOISE_SEEDS = (\[.*\])", _im_src, re.M).group(1)) == [1, 2, 3], cls="design")
word("ImageNet: pre-specified outcome class", "The\noutcome: the gap transfers but is not specific to batch normalization",
     F("imnet_outcome") == "transfers at scale, not specific to batch normalization" and F("imnet_H1") and not F("imnet_H2"))
word("ImageNet: every informative pair positive but one",
     "A verified\npositive gap appears at every informative pair but one",
     sum(_ninf[m_] - _npi[m_] for m_ in _IMF) == 1 and sum(len(x) for x in _neg.values()) == 1)
_neg_m = [m_ for m_ in _neg if _neg[m_]]
_neg_p = [p for p in _IMF[_neg_m[0]]["pairs"] if p["v"] == _neg[_neg_m[0]][0]][0] if _neg_m else None
check("ImageNet: the negative pair", "EfficientNet-B0 at $v = @$ (verified negative,\n$@$)",
      _neg_p["v"] if _neg_p else -1, _neg_p["gap"] if _neg_p else -1)
word("ImageNet: the negative pair is EfficientNet-B0's", "EfficientNet-B0 at $v =", _neg_m == ["efficientnet_b0"])
check("ImageNet: LN larger from v = 0.021", "Descriptively, at $v \\ge @$\nevery layer-normalized model's gap exceeds every batch-normalized one's, over all pairs, informative\nor not (at $v = @$,\n$+@$ for ViT-B/16 against $+@$ for ResNet-50 V1",
      F("imnet_ln_above_bn_from"), 0.042, _g42["vit_b_16"], _g42["resnet50_v1"])
word("ImageNet: ResNet-50 V1 has the largest BN gap at 0.042", "for ViT-B/16 against $+0.102$ for ResNet-50 V1, the largest batch-normalized\ngap at that $v$",
     max(_IMBN, key=_g42.get) == "resnet50_v1" and F("imnet_bn_gap_max_at_042") == _g42["resnet50_v1"])
word("ImageNet: every LN gap above every BN gap at v >= 0.021, not below", "every layer-normalized model's gap exceeds every batch-normalized one's",
     F("imnet_ln_above_bn_from") == 0.021 and max(_g42, key=_g42.get) == "vit_b_16"
     and all(min(p["gap"] for l_ in _IMLN for p in _IMF[l_]["pairs"] if p["v"] == v) > max(p["gap"] for b_ in _IMBN for p in _IMF[b_]["pairs"] if p["v"] == v)
             for v in _imv if v >= 0.021))
check("ImageNet: inverse map restores", "the drift member errs within\n$@$ of the unmapped diffusion member at every informative pair (seed means; the rule's\nfloor is at most $@$ per seed)",
      F("imnet_inv_restore_max"), F("imnet_floor_max"), rnd="up")
_r042 = {m_: [p["bn_gap"] for p in _IMR[m_]["pairs"] if p["v"] == 0.042][0] for m_ in ("resnet50_v1", "resnet50_v2")}
check("ImageNet: BN-adapt", "shrinks the gaps at $v \\le @$ to at most $@$ and\nEfficientNet-B0's to at most $@$ at every $v$, but leaves $@$ and $@$ in\nResNet-50 V1 and V2 at $v = @$ and raises V2's at $v = @$ from $@$, its\nfrozen gap in the shuffled rerun, to $@$",
      0.005, F("imnet_bn_small_v_max"), F("imnet_bn_effnet_max"), _r042["resnet50_v1"], _r042["resnet50_v2"], 0.042,
      0.089, F("imnet_r2_v2_089", "frozen"), F("imnet_r2_v2_089", "bnadapt"), rnd=[None, "up", "up", None, None, None, None, None, None])
# round 21: the mapped-back comparison is not the rule's floor (that is the gap between the two mapped-back
# members); guard against the old wording coming back
if re.search(r"Mapped\s+back[^.]{0,60}\(the\s+rule's\s+floor\)", BODY):
    FAILS.append("ImageNet: the mapped-back drift member against the unmapped diffusion member is called the rule's floor")
else:
    PASSES += 1
word("ImageNet: BN-adapt shrinks the small-v gaps", "shrinks the gaps at",
     all(abs(p["bn_gap"]) < abs(p["gap"]) for m_ in _IMR for p in _IMR[m_]["pairs"] if p["v"] <= 0.005))
# round 22: the zero-padding analogy was removed (EfficientNet-B0 also pads with zeros and BN-adapt closes its gaps)
word("ImageNet: BN-adapt raises an informative gap, both from the rerun", "its\nfrozen gap in the shuffled rerun",
     F("imnet_r2_v2_089", "informative") and F("imnet_r2_v2_089", "bnadapt") > F("imnet_r2_v2_089", "frozen") > 0
     and math.isclose(F("imnet_r2_v2_089", "frozen"), [p["gap"] for p in _IMR["resnet50_v2"]["pairs"] if p["v"] == 0.089][0]))
# round 20: "ImageNet: no oracle, models never saw fog" left Section 5.7 for page length; the
# Limitations sentence (checked below) states both
word("ImageNet: BN-adapt from the shuffled rerun", "With shuffled batches BN-adapt shrinks the gaps",
     "randperm" in _im_src and set(_IMR) == set(_IMBN))
# abstract, contributions, Section 5.4, discussion, limitations, conclusion
# (final audit) the abstract's one clause follows the outcome class (rules/2026-10-21: "The abstract gets only one
# clause, according to the outcome class"): not specific to batch normalization
word("abstract: ImageNet clause states the outcome class", "six pretrained ImageNet\nclassifiers with batch or layer normalization, never trained on fog, err more",
     F("imnet_H1") and not F("imnet_H2") and "not specific to batch normalization" in F("imnet_outcome"))
for _lab, _t in (("abstract", "classifiers with batch or layer normalization, never trained on fog, err more on the\nlower-contrast member"),
                 ("contributions", "Six classifiers, never trained on fog,\nshow the gap with batch or layer normalization, larger with layer normalization at\nequivalent noise variance $v \\ge 0.021$"),
                 ("conclusion", "six pretrained ImageNet classifiers with batch or\nlayer normalization err more at"),
                 ("discussion", "The fog gap also appears in all six pretrained ImageNet classifiers we tested"),
                 ("Section 5.4", "never trained on fog, partly widen it again: there the gap appears with\nbatch or layer normalization")):
    word(f"ImageNet in the {_lab}", _t, _never_fog and _im_all_show
         and min(_g42[m_] for m_ in _IMLN) > max(_g42[m_] for m_ in _IMBN) and F("imnet_ln_above_bn_from") == 0.021
         and sum(_ninf[m_] - _npi[m_] for m_ in _IMF) == 1)
check("contributions: LN larger from", "larger with layer normalization at\nequivalent noise variance $v \\ge @$", F("imnet_ln_above_bn_from"))
for _lab, _t in (("abstract", "err more on the lower-contrast member at $@$ of $@$\ninformative pairs"),
                 ("conclusion", "layer normalization err more at $@$ of their $@$ informative pairs")):
    check(f"ImageNet in the {_lab}: positive of informative pairs", _t, F("imnet_positive_total"), F("imnet_informative_total"))
word("contributions: ImageNet models never trained on fog, three of each normalization", "Six classifiers, never trained on fog,\nshow the gap with batch or layer normalization",
     _never_fog and sorted(_im_bn_ln.values()) == ["bn"] * 3 + ["ln"] * 3)
word("abstract: equal-information fog pairs show the mix, at both scales", "On fog pairs with equal Bayes risk, six pretrained ImageNet",
     F("imnet_positive_total") >= 2 and F("imnet_H1") and _every_seed)
check("mechanism: LN larger from", "layer-normalized ImageNet models at $v \\ge @$, whose", F("imnet_ln_above_bn_from"))
# round 21: "mechanism: BN-adapt closes most of the ImageNet gap at small v" removed with its clause (the
# ImageNet BN-adapt result is reported in Section 5.7 in both directions)
word("mechanism: does not cover the layer-normalized gaps", "It does not cover the larger gaps of the\nlayer-normalized ImageNet models",
     _never_fog and min(_g42[m_] for m_ in _IMLN) > max(_g42[m_] for m_ in _IMBN))
noted("mechanism: where layer normalization acts", "acts per token (or position) across channels after a patch embedding with a\nbias",
      "torchvision 0.29 source: ViT conv_proj and Swin patch embedding are nn.Conv2d with the default bias, followed by "
      "nn.LayerNorm over channels per token; ConvNeXt's LayerNorm2d normalizes over channels per position; our CIFAR "
      "variant is nn.GroupNorm(1, C) (kaggle_oct3_runner/runner.py)")
word("mechanism: our layer normalization is single-group", "unlike our single-group\nvariant",
     "return nn.GroupNorm(1, channels)" in src("kaggle_oct3_runner/runner.py"), cls="design")
word("limitations: clean pretraining, no ImageNet oracle", "We used only clean-pretrained\nImageNet models, without oracles",
     _never_fog and "oracle" not in _im_src.lower(), cls="design")
# (review 27) the batch order, a lesson for BN-adapt in Section 5.7 (the log item moved to CHANGELOG.md)
design("batch order: batch and classes", "so that each batch of $@$ held $@$ classes",
       const(_IMS, r"^BATCH = (\d+)"), const(_IMS, r"^BATCH = (\d+)") / const(_IMS, r"^PER_CLASS = (\d+)"))
check("batch order: BN-adapt clean errors, class order and shuffled", "the clean error under BN-adapt was $@$ for\nEfficientNet-B0 and $@$ and $@$ for ResNet-50 V1 and V2, against $@$, $@$\nand $@$ with the images shuffled once",
      *[_IMF[m_]["clean_bnadapt"] for m_ in ("efficientnet_b0", "resnet50_v1", "resnet50_v2")],
      *[_IMR[m_]["clean_bnadapt"] for m_ in ("efficientnet_b0", "resnet50_v1", "resnet50_v2")])
_swin = src("oct21/imnet-fog-swin-t/imnet_fog.py")
_first_dirs = ["resnet50-v1", "resnet50-v2", "efficientnet-b0", "vit-b-16", "convnext-tiny"]
word("batch order: first runs in class order, reruns shuffled", "with the images in class\norder",
     all("randperm" not in src(f"oct21/imnet-fog-{d}/imnet_fog.py") for d in _first_dirs)
     and all("randperm" in src(f"oct21/imnet-fog-{d}-r2/imnet_fog.py") for d in ("resnet50-v1", "resnet50-v2", "efficientnet-b0"))
     and "randperm" in _swin and set(_IMR) == set(_IMBN) and F("imnet_r2_same_decision"), cls="design")
# Table 7 rows
_summ = src("oct21/summarize.py")
design("rules: ImageNet, H1 as written", "Transfers (at least $@$ of the $@$ batch-normalized models with a positive verified gap at $\\ge @$ informative pairs)",
       2 if "h1 = len(bn_hits) >= 2" in _summ else -1, len(_IMBN), 2 if "n_pos(m) >= 2]" in _summ else -1)
check("rules: ImageNet, counts", "informative pairs): held, all $@$. Specific to batch normalization (no layer-normalized model doing so, and layer-normalized gaps below half the batch-normalized ones): failed, all $@$ do so",
      sum(_npi[m_] >= 2 for m_ in _IMBN), sum(_npi[m_] >= 2 for m_ in _IMLN))
word("rules: ImageNet, H2 as written", "and layer-normalized gaps below half the batch-normalized ones",
     "g_ln < 0.5 * mean(g_bn)" in _summ and "h2 = not ln_hits" in _summ, cls="design")
word("rules: ImageNet outcome", "held, all $3$. Specific to batch normalization",
     F("imnet_H1") and not F("imnet_H2") and sum(_npi[m_] >= 2 for m_ in _IMBN) == 3 == sum(_npi[m_] >= 2 for m_ in _IMLN))
word("rules: ImageNet, one negative gap", "failed, all $3$ do so. One verified negative gap", sum(len(x) for x in _neg.values()) == 1)
word("rules: ImageNet, outcome class named", "One verified negative gap. Outcome: transfers, not specific to batch normalization",
     F("imnet_outcome") == "transfers at scale, not specific to batch normalization")
# A11: the time column of the ImageNet row, and "the known L_t^{-1}" of Section 5.7
word("rules: ImageNet rule written before the runs", "Pretrained ImageNet models (Sec.~\\ref{sec:imnet}) & Before the runs &",
     "Status: APPROVED by the user on 21 October 2026" in src("rules/2026-10-21_imagenet_and_single_blur.md"), cls="design")
word("ImageNet: the inverse map is the known one", "Mapped back by the known $L_t^{-1}$, the drift member",
     all(x in _im_src for x in ("def fog_t_for_v", "err_inv")), cls="design")
word("rules caption: ImageNet seeds and informative pairs", "for the pretrained ImageNet models the seeds are noise draws for one fixed model, and only informative pairs count",
     all(_IMF[m_]["seeds"] == [1, 2, 3] for m_ in _IMF) and "informative = all(" in _summ)
_bj = F("blur_joint")
_bjf, _bjp = F("blur_joint_full"), F("blur_joint_ps15")
_O27 = "kaggle_oct27_runner/runner.py"
check("rules: single-model blur", "Single-model blur pair, 15 epochs, per batch (Sec.~\\ref{sec:cifar}) & Before the runs & Ratio above $@$ in every seed, $@$ from seed means: replicates", 1, _bj["ratio_of_means"])
# (review 25) the two pre-specified reruns of 27 October
check("rules: 200-epoch blur", "200 epochs (Sec.~\\ref{sec:cifar}) & Before the runs & Ratio above $@$ in every seed, $@$ from seed means: replicates", 1, _bjf["ratio_of_means"])
check("rules: per-sample blur", "per-sample augmentation (15 epochs; Sec.~\\ref{sec:setup}, Table~\\ref{tab:blur-budget}) & Before the runs & Ratio above $@$ in every seed, $@$ from seed means: replicates", 1, _bjp["ratio_of_means"])
design("rules: 27 October epochs", "Single-model blur pair, @ epochs (Sec.", const(_O27, r"^FULL_EPOCHS = (\d+)"))
design("rules: 27 October epochs (15)", "per-sample augmentation (@ epochs; Sec.", const(_O27, r"^EPOCHS = (\d+)"))
design("rules: 21 October epochs and augmentation", "Single-model blur pair, @ epochs, per batch (Sec.", const(_O27, r"^EPOCHS = (\d+)") if F("blur_joint", "per_sample_aug") == [False] else -1)
word("rules: both 27 October reruns replicate, rule written before them", "Table~\\ref{tab:blur-budget}) & Before the runs",
     _bjf["outcome"] == _bjp["outcome"] == "replicates" and min(_bjf["ratio_per_seed"] + _bjp["ratio_per_seed"]) > 1
     and len(_bjf["seeds"]) == len(_bjp["seeds"]) == 3
     and "decision rules written before the runs, 27 October 2026" in src("rules/2026-10-27_blur_full_budget.md"))
word("rules: single-model blur replicates", "in every seed, $7.4$ from seed means: replicates",
     _bj["outcome"] == "replicates" and min(_bj["ratio_per_seed"]) > 1 and len(_bj["seeds"]) == 3)
# Section 5.2 and the 7.4 in the abstract, contributions and conclusion
check("single-model blur pair", "gives a $@$-fold ratio ($@$ to $@$ per seed;\nreplicating by our rule) at less similar frozen errors ($@$, $@$); against\nthat run's oracles, a $@$-fold larger avoidable gap times a $@$-fold larger recovered fraction",
      _bj["ratio_of_means"], min(_bj["ratio_per_seed"]), max(_bj["ratio_per_seed"]), _bj["frozen_det"], _bj["frozen_heat"],
      _bj["gap_ratio"], _bj["recovered_ratio"])
word("single-model blur: rule outcome and the identity", "replicating by our rule",
     _bj["outcome"] == "replicates" and math.isclose(_bj["gap_ratio"] * _bj["recovered_ratio"], _bj["ratio_of_means"], rel_tol=1e-9))
word("single-model blur: trained on both blurs", "with a single frozen\nmodel, trained for 15 epochs on clean images and on",
     len(glob.glob(os.path.join(ROOT, "oct21", "blur-joint-s*"))) == 3)
_bjsrc = src("kaggle_oct3_runner/runner.py")
design("single-model blur: training points", "on $t = @$ and $@$ of both blurs\n(a fifth of the images each)",
       *[t for t in eval(re.search(r"^BLUR_GRID = dict\(train_ts=(\[[^]]*\])", _bjsrc, re.M).group(1)) if t > 0])
word("single-model blur: five equal parts", "(a fifth of the images each)",
     'grid = [("gauss_blur", 0.0)] + [(fam, t) for fam in BLUR_JOINT_FAMILIES for t in BLUR_GRID["train_ts"] if t > 0]' in _bjsrc
     and "n_per = N_TRAIN_IMG // len(grid)" in _bjsrc and "epochs=EPOCHS)" in _bjsrc, cls="design")
# (review 30) "contributions: single-model blur" removed with its clause; the reruns' ratios are stated and checked
# in Section 5.2 and the conclusion
check("conclusion: single-model blur", "a $7.2$-fold difference (confirmed by pre-specified\nsingle-model reruns, $@$ at 15 epochs and $@$ at 200)", _bj["ratio_of_means"], _bjf["ratio_of_means"])
_ep15, _ep200 = const(_O27, r"^EPOCHS = (\d+)"), const(_O27, r"^FULL_EPOCHS = (\d+)")
check("contributions: the reruns' oracle-measured split", "($@$ at @ epochs and $@$ at @ in the reruns;", _bj["gap_ratio"], _ep15, _bjf["gap_ratio"], _ep200)
# (review 30) "contributions: rerun epochs" removed with the contribution's rerun clause
design("conclusion: rerun epochs", "$7.4$ at @ epochs and $12.4$ at @) in the error", _ep15, _ep200)
word("contributions and conclusion: the reruns confirmed the ratio", "single-model reruns",
     _bj["outcome"] == _bjf["outcome"] == "replicates" and _bj["epochs"] == [_ep15] and _bjf["epochs"] == [_ep200])
# 200-epoch rerun (Section 5.2)
check("200-epoch blur rerun", "gives a $@$-fold ratio\n($@$ to $@$ per seed; replicating) and, against 200-epoch oracles, a $@$-fold\nlarger avoidable gap times a $@$-fold larger recovered fraction",
      _bjf["ratio_of_means"], min(_bjf["ratio_per_seed"]), max(_bjf["ratio_per_seed"]), _bjf["gap_ratio"], _bjf["recovered_ratio"])
word("200-epoch blur rerun: recipe, rule and identity", "A second rerun with the standard 200-epoch recipe (per-sample crop and\nflip, one frozen model, the same five training points)",
     _bjf["outcome"] == "replicates" and _bjf["epochs"] == [_ep200] and _bjf["per_sample_aug"] == [True]
     and F("blur_oracle_full_epochs") == [_ep200]
     and math.isclose(_bjf["gap_ratio"] * _bjf["recovered_ratio"], _bjf["ratio_of_means"], rel_tol=1e-9)
     and 'BLUR_JOINT_JOBS = ("blur_joint", "blur_joint_ps15", "blur_joint_full")' in src(_O27)
     and "PER_SAMPLE_AUG = FULL_BUDGET or" in src(_O27), cls="design")
# (review 26) the recipe's effect on the oracle's and BN-adapt's own errors, against the 15-epoch single-model rerun
# (review 30) BN-adapt's own errors left the sentence (frozen error minus error removed, both in Table blur-budget)
check("200-epoch blur rerun: what the longer recipe changes", "lowers the deterministic-blur oracle's\nerror from the per-batch 15-epoch rerun's $@$ to $@$ but not the heat-equation blur oracle's ($@$ to\n$@$)",
      _bj["oracle_det"], _bjf["oracle_det"], _bj["oracle_heat"], _bjf["oracle_heat"])
_longer = (_bjf["oracle_det"] < _bj["oracle_det"] and _bjf["bn_err_det"] < _bj["bn_err_det"]
           and _bjf["oracle_heat"] >= _bj["oracle_heat"] and _bjf["bn_err_heat"] >= _bj["bn_err_heat"])
word("200-epoch: against the 15-epoch single-model rerun", "The longer recipe lowers the deterministic-blur oracle's",
     _longer and _bj["epochs"] == [_ep15] and _bjf["epochs"] == [_ep200])
word("200-epoch: no slack exposed under heat, not shown tight", "since an oracle bounds the Bayes risk only from above, this does not show\nthat the latter is tight", _longer)
# the per-sample augmentation rerun (footnote in Section 4.3)
check("footnote: per-sample augmentation", "gives a blur ratio\nof $@$, against $@$ per batch", _bjp["ratio_of_means"], _bj["ratio_of_means"])
word("footnote: per-sample augmentation is the only change", "A 15-epoch rerun of the\nsingle-model blur pair (Section~\\ref{sec:cifar}) whose only change is per-sample augmentation",
     _bjp["epochs"] == _bj["epochs"] == [_ep15] and _bjp["per_sample_aug"] == [True] and _bj["per_sample_aug"] == [False]
     and _bjp["outcome"] == "replicates" and 'PER_SAMPLE_AUG = FULL_BUDGET or JOB == "blur_joint_ps15"' in src(_O27), cls="design")
# limitations: training budgets
check("limitations: 200-epoch blur rerun", "where the blur ratio of the\n15-epoch rerun held ($@$ against $@$)", _bjf["ratio_of_means"], _bj["ratio_of_means"])
design("limitations: 15-epoch rerun", "where the blur ratio of the\n@-epoch rerun held", _ep15)
# abstract
# (review 28) the reruns confirm the ratio, not its oracle-measured split (their rule covers only the ratio)
word("abstract: the ratio confirmed by pre-specified single-model reruns", "In an exploratory comparison\nconfirmed by pre-specified reruns",
     _bj["outcome"] == _bjf["outcome"] == "replicates")
# the ImageNet table: caption and header (the data rows are covered by the stale-table check)
check("ImageNet table: images", "mean over three noise seeds of one fixed model on $@$ validation images (ten per class)",
      1000 * const(_IMS, r"^PER_CLASS = (\d+)"))
design("ImageNet table: informative thresholds", "(a member above $@$ error or within $@$ of the clean error)",
       0.95 if "e < 0.95" in src("oct21/summarize.py") else -1, 0.01 if 'clean["err"] + 0.01' in src("oct21/summarize.py") else -1)
check("ImageNet table: rerun change", "whose largest change of a frozen gap is $@$", F("imnet_r2_max_gap_change"))
_sj = json.load(open(os.path.join(ROOT, "oct21", "summary.json")))
word("ImageNet table: what summary.json holds", "per-seed gaps and each pair's largest floor are in \\texttt{oct21/summary.json} of the code archive, the errors on both members at $v = 0.042$ in Figure~\\ref{fig:rank}, and every per-seed error in the result files",
     all("gaps" in p and len(p["gaps"]) == 3 and "floor" in p for m_ in _sj["imnet_first"] for p in _sj["imnet_first"][m_]["pairs"])
     and all("err_inv" in r and r["seed"] in (1, 2, 3) for d_ in _first_dirs + ["swin-t"]
            for r in load(glob.glob(os.path.join(ROOT, f"oct21/imnet-fog-{d_}/output/*.jsonl"))[0].replace(ROOT + os.sep, ""))
            if r["family"] != "clean"), cls="design")
word("ImageNet table: noise draw only", "with noise seeds in place of training seeds, so only against the variation of the noise draw",
     all(_IMF[m_]["seeds"] == [1, 2, 3] for m_ in _IMF), cls="design")
design("ImageNet table: header v", "Model & error & $@$ & $@$ & $@$ & $@$ & $@$ & $@$ & $|$gap$|$", *_imv)
word("ImageNet table: frozen rows from the first runs, Swin-T shuffled", "which come from the first runs (class-ordered batches, except Swin-T)",
     "randperm" in _swin and all("randperm" not in src(f"oct21/imnet-fog-{d}/imnet_fog.py") for d in _first_dirs), cls="design")
word("ImageNet table: BN-adapt rows", "they carry no stars, take their parentheses from that rerun's frozen errors, and give BN-adapt's clean error",
     all(x in src("paper/make_tables.py") for x in ('key == "gap" and p["verified"]', "_imcell(p, 'bn_gap') for p in _IMR", "_IMR[m_]['clean_bnadapt']")), cls="design")
word("ImageNet table: rule on frozen rows only", "The rule is applied to frozen rows only", "err_bnadapt" not in _summ[_summ.index("verified ="):_summ.index("bn = None")], cls="design")
word("ImageNet table: last two columns", "the smallest per-seed $|$gap$|$ and the largest per-seed floor",
     all(math.isclose(F("imnet_floor_max_model", m_), max(p["floor"] for p in _IMF[m_]["pairs"] if p["informative"])) for m_ in _IMF), cls="design")

# =========================================================================== the ranking on the two members (review 27, fig:rank)
_RK = F("imnet_rank")
_tau = {float(v): r_["tau"] for v, r_ in _RK.items()}
check("ranking: tau in the introduction", "(Kendall's $\\tau$ from $@$ to $@$; Figure~\\ref{fig:rank})", _tau[0.0025], _tau[0.042])
check("ranking: tau in Section 5.7", "(Kendall's $\\tau$ of $@$, $@$, $@$, $@$ and $@$ from\n$v = @$ to $@$, $@$ to $@$ across noise seeds;",
      *[_tau[v] for v in (0.0025, 0.005, 0.01, 0.021, 0.042)], 0.0025, 0.042, min(_RK["0.042"]["tau_seeds"]), max(_RK["0.042"]["tau_seeds"]))
word("ranking: six informative models up to 0.042", "almost unrelatedly at\n$v = 0.042$ (Kendall's",
     all(_RK[v]["n"] == 6 for v in ("0.0025", "0.005", "0.01", "0.021", "0.042")))
check("ranking: introduction's v", "almost unrelatedly at $v = @$\n(Kendall's", 0.042)
check("ranking: Section 5.7's v", "almost unrelatedly at\n$v = @$ (Kendall's", 0.042)
_rk42 = F("imnet_rank_042")
word("ranking: ViT-B/16 best on diffusion, fifth on drift", "ViT-B/16 is the best\nof the six on the diffusion member and the fifth on the drift member",
     _rk42["err_diffuse"]["vit_b_16"] == 1 and _rk42["err_drift"]["vit_b_16"] == 5)
# (review 28) both rankings order avoidable error only; (review 29) the Bayes risk is a property of each member, not of
# the models
word("ranking: both rankings order avoidable error only", "Since each member has a single\nBayes risk, the same for all six models, and the two members share it, both rankings\norder avoidable error (error above the Bayes risk) only; that they disagree means a robustness ranking on one\ncorruption need not hold on another that carries the same information",
     _tau[0.042] < 0.5 and _RK["0.042"]["discordant"] > 0 and "label{prop:equivalence}" in BODY)
word("ranking: Section 5.7, both rankings avoidable error", "both rankings order avoidable error only, since each member has a\nsingle Bayes risk, the same for all six models", _tau[0.042] < 0.5)
word("ranking: tau is computed as in Table 16, over informative models", "from three-seed means of the informative models",
     all(r_["models"] == [m_ for m_ in IM_ORDER if [p for p in _IMF[m_]["pairs"] if p["v"] == float(v)][0]["informative"]]
         for v, r_ in _RK.items()), cls="design")
check("ranking caption: v with three models", "at $v = @$ only three models are informative", 0.089)
word("ranking caption: three informative at 0.089", "only three models are informative (open marker)", _RK["0.089"]["n"] == 3)
check("ranking caption: panel b v", "on the two members at $v = @$; batch-normalized", 0.042)
word("ranking caption: definitions and sampling", "Up to sampling error, any model's error on the diffusion member bounds the common Bayes risk from above, so each model's drift error minus the lowest diffusion error is a lower bound on its avoidable error",
     "prop:equivalence" in BODY, cls="design")
design("ranking caption: informative thresholds", "if its error on both members is below $@$ and more than $@$ above its clean error",
       0.95 if "e < 0.95" in src("paper/facts.py") else -1, 0.01 if "clean_[\"err\"] + 0.01" in src("paper/facts.py") else -1)
word("ranking: discussion, information-equivalent", "so a ranking on one corruption need not hold on an\ninformation-equivalent one", _tau[0.042] < 0.5)
word("ranking: discussion, reordered", "it\nreorders them between members of equal Bayes risk", _tau[0.042] < 0)
word("ranking: drawn from imnet_rank", "includegraphics[width=\\linewidth]{figures/fig_rank.pdf}",
     'F_["imnet_rank"]' in src("paper/make_figures.py") and "fig_rank.pdf" in json.load(open(os.path.join(HERE, "figures", "fig_sources.json")))["figures"], cls="design")

# =========================================================================== ImageNet: a common witness without an oracle (review 28)
_CW = F("imnet_common_witness")
_cwv = {float(v): r_ for v, r_ in _CW.items()}
# (review 29) one Bonferroni correction over all witness and model bounds, so that "every model" holds jointly at 5%
_fsrc = src("paper/facts.py")
from statistics import NormalDist as _ND
_norm_ppf = _ND().inv_cdf
check("common witness: K, its parts and the images", "one Bonferroni correction runs jointly over all $@$ bounds: the $@$\nwitness bounds (one per witness, model and $v$, conservatively, since a witness's bound does\nnot depend on the model) and the $@$ bounds on\nthe certified models' own errors (one per model and $v$), so that all hold together at\nlevel $@$; margins use the $@$ images",
      F("imnet_common_witness_K"), F("imnet_common_witness_K_witness"), F("imnet_common_witness_K_model"), 0.05,
      1000 * const(_IMS, r"^PER_CLASS = (\d+)"), cls="design")
word("common witness: K is witness x model x v plus model x v, one correction", "one Bonferroni correction runs jointly over all $252$ bounds",
     F("imnet_common_witness_K_witness") == len(_IMV_ALL) * 6 * 6 and F("imnet_common_witness_K_model") == len(_IMV_ALL) * 6
     and F("imnet_common_witness_K") == F("imnet_common_witness_K_witness") + F("imnet_common_witness_K_model")
     and abs(F("imnet_common_witness_z") - _norm_ppf(1 - 0.05 / F("imnet_common_witness_K"))) < 1e-6
     and "_Kw = _Kw_w + _Kw_m\n_zKw = _norm.ppf(1 - 0.05 / _Kw)" in _fsrc
     and "_ub = {w_: _P[w_][\"err_diffuse\"] + _zKw * _se(" in _fsrc
     and "_c = {m_: _P[m_][\"err_drift\"] - _zKw * _se(_P[m_][\"err_drift\"]) - _ub[_w]" in _fsrc, cls="design")
design("common witness: Section 5.5's own margin is one-sided at 5%", "where each model's own margin is one-sided at\nlevel $@$",
       0.05 if "return [max(0.0, e - _z1 * _se(e) - ub) for e in errs]" in _fsrc and "_z1, _z3 = _norm.ppf(0.95)" in _fsrc else -1)
word("common witness: ViT-B/16 at every v", "ViT-B/16 is\nthe witness at every $v$", all(r_["witness"] == "vit_b_16" for r_ in _CW.values()))
check("common witness: the bounds", "every informative model's avoidable error on the drift\nmember is at least $@$, $@$, $@$ and $@$ at $v = @$, $@$, $@$\nand $@$",
      *[_cwv[v]["min_informative"] for v in (0.01, 0.021, 0.042, 0.089)], 0.01, 0.021, 0.042, 0.089,
      rnd=["down"] * 4 + [None] * 4)
word("common witness: every informative model certified there", "every informative model's avoidable error on the drift",
     all(_cwv[v]["n_positive"] == len(_cwv[v]["informative"]) for v in (0.01, 0.021, 0.042, 0.089)))
# exact equality: 0.005 would round to 0.01 under check()
_cw_last0 = max(v for v in _cwv if _cwv[v]["min_informative"] <= 0)
# (final audit) the small-v exception in full: at the smallest v only the batch-normalized models are certified,
# at the next all but ViT-B/16; above that every informative model
_bn3 = ["efficientnet_b0", "resnet50_v1", "resnet50_v2"]
word("common witness: at the smallest v only the batch-normalized models", "at $v = 0.0025$ it certifies only the three batch-normalized models",
     sorted(m_ for m_, c_ in _cwv[0.0025]["cert"].items() if c_ > 0) == _bn3 and len(_cwv[0.0025]["informative"]) == 6)
word("common witness: at v = 0.005 all but ViT-B/16", "and at $v = 0.005$ all\nbut ViT-B/16",
     [m_ for m_, c_ in _cwv[0.005]["cert"].items() if c_ <= 0] == ["vit_b_16"] and len(_cwv[0.005]["informative"]) == 6)
check("common witness: the two smallest v", "at $v = @$ it certifies only the three batch-normalized models, and at $v = @$ all",
      min(_cwv), sorted(_cwv)[1])
word("common witness: treated as fixed, recipes tuned on the validation set", "treat the pretrained models as fixed, although their recipes were tuned on\nthe ImageNet validation set",
     "IMAGENET1K_V1" in src(_IMS), cls="design")
for _lab, _t in (("caption", "with binomial margins corrected jointly over all bounds, every model's is at least $@$ at this $v$"),
                 ("abstract", "where every model's avoidable error on that member is certified, without an oracle, to\nbe at least $@$")):
    check(f"common witness in the {_lab}", _t, _cwv[0.042]["min_informative"], rnd="down")
check("common witness in the introduction", "drift member is at least $@$ at $v = @$, jointly\nfor all six", _cwv[0.042]["min_informative"], 0.042, rnd=["down", None])
word("common witness in the introduction: all six informative and certified", "jointly\nfor all six",
     len(_cwv[0.042]["informative"]) == 6 == _cwv[0.042]["n_positive"])
# (review 29) the abstract gives the range of tau, not one severity: 1.00 at the mildest, -0.07 at the most severe v with
# all six informative
check("abstract: tau from mild to the highest severity with six", "(Kendall's $\\tau$ from\n$@$ to $@$), where every model's",
      _tau[min(_tau)], _tau[0.042])
_v6 = [float(v) for v, r_ in _RK.items() if r_["n"] == 6]
word("abstract: alike at mild severity, almost unrelated at the highest severity with all six informative",
     "The members rank the six alike at mild\nseverity, almost unrelatedly at the highest\nseverity with all six informative",
     max(_v6) == 0.042 and abs(_tau[min(_tau)] - 1.0) < 1e-9 and _tau[0.042] == min(_tau[v] for v in _v6)
     and _cwv[0.042]["min_informative"] > 0)
# Proposition 1's conditions for the ImageNet inputs, from the script that ran them
_ims = src(_IMS)
design("ImageNet: centre crop", "Fog is applied to the $@\\times@$ centre\ncrop", 224 if "T.CenterCrop(224)" in _ims else -1, 224 if "T.CenterCrop(224)" in _ims else -1)
design("ImageNet: haze point", "with haze point $A = @$, so Proposition", const(_IMS, r"^A = ([\d.]+)"))
# (review 30) "as stored": the models run under float16 autocast (part of each classifier)
word("ImageNet: float16 autocast inside the classifier", "the models then run under \\texttt{float16} autocast",
     "torch.autocast(device_type=DEVICE.type, dtype=torch.float16" in _ims, cls="design")
word("ImageNet: Proposition 1 holds for the inputs as evaluated", "in $[0,1]$, before each model's normalization, unclipped and in \\texttt{float32}",
     ".float() / 255.0" in _ims and "x = A + (x - A) * beta + std * noise          # no clipping" in _ims
     and "x = (x01 - MEAN.to(x01.device)) / STD.to(x01.device)" in _ims and "clamp" not in _ims, cls="design")
SPANS.extend((m_.start(), m_.end(), "design") for m_ in re.finditer(re.escape(r"crop in $[0,1]$"), BODY))
# (review 29) Proposition 1 holds up to float32 rounding: the float32 step at the largest input over the noise
# standard deviation, largest over both members and every v (regime parameters from the script that ran them)
check_sci("ImageNet: float32 step over the noise standard deviation", "up to \\texttt{float32} rounding, whose step is at most $@$ times\nthe noise standard deviation",
          F("imnet_f32_step_over_sd"), rnd="up")
word("ImageNet: the float32 ratio uses the script's regimes", "up to \\texttt{float32} rounding",
     '"kaggle_imnet_fog/imnet_fog.py"' in _fsrc and "np.spacing(np.float32(1 + 6 * _sd))" in _fsrc
     and len(re.findall(r'"(?:drift|diffuse)": dict\(a=[\d.]+, sigma=[\d.]+\)', src(_IMS))) == 2
     and _IMS == "kaggle_imnet_fog/imnet_fog.py", cls="design")
# (review 29) the introduction answers "undo the map and the gap closes": it does, and frozen error does not show it
check("introduction: the inverse map closes the gap", "undoing the known contrast map brings each model's\ndrift-member error within $@$ of its diffusion-member error at every informative\npair",
      F("imnet_inv_restore_max"), rnd="up")
word("introduction: standardization closes it on CIFAR-10 (not tried on ImageNet)", "and on CIFAR-10 a model\ntrained on images standardized one by one has no gap",
     _npos["fjstd"] == 0 and all(abs(q["d_raw_mean"]) < 0.01 for q in _N["fjstd"].values())
     and "standardiz" not in src(_IMS).lower())
word("introduction: frozen error does not show it", "the point is that frozen error,\nand the rankings built on it, do not show that it is avoidable",
     F("imnet_positive_total") >= 2 and _tau[0.042] < 0.5)
# CHANGELOG.md names theorems, propositions and appendices, never their numbers (they change)
_bad_ref = re.search(r"\b(?:Corollary|Proposition|Theorem|Lemma|Appendix|Table|Figure)\s+[A-Z0-9]\b", src("CHANGELOG.md"))
if _bad_ref:
    FAILS.append(f"CHANGELOG.md: numbered reference {_bad_ref.group()!r}")
else:
    PASSES += 1

# =========================================================================== figures of round 24
_mf = src("paper/make_figures.py")
import hashlib
_fsrc = os.path.join(HERE, "figures", "fig_sources.json")
_fsrc = json.load(open(_fsrc)) if os.path.exists(_fsrc) else {}
for _fg in ("fig_examples.pdf", "fig_pairs.pdf"):
    if (os.path.exists(os.path.join(HERE, "figures", _fg)) and _fg in _fsrc.get("figures", [])
            and _fsrc.get("facts_sha256") == hashlib.sha256(open(os.path.join(HERE, "facts.json"), "rb").read()).hexdigest()):
        PASSES += 1
    else:
        FAILS.append(f"figure {_fg} was not drawn from the current facts.json: rerun paper/make_figures.py")
word("fig:pairs draws the tables' fields", "Matched fog pairs: error of the drift member minus that of the diffusion member",
     all(f'("{k}"' in _mf for k in ("fjf_pairs", "fjr_pairs", "fjgn_pairs", "fjln_pairs", "fjstd_pairs", "fc_pairs"))
     and 'F_["imnet_first"]' in _mf and '"d_raw_mean"' in _mf and '"d_raw"' in _mf and 'p["informative"]' in _mf
     and 'F_["imnet_negative"]' in _mf, cls="design")
word("fig:examples: the run's corruption code, unclipped, shown clipped", "shown clipped to $[0,1]$ (the corruptions themselves are\nunclipped)",
     "ast.parse(open(_RUNNER).read())" in _mf and "np.clip(" in _mf and "no clipping anywhere" in src("kaggle_oct3_runner/runner.py"),
     cls="design")
word("fig:examples: mapped-back members coincide", "the mapped-back\nmembers coincide",
     'assert np.allclose(members["fog_drift"][1], members["fog_diffuse"][1]' in _mf
     and 'assert np.allclose(_im[f"drift_v{key}_inv"]' in _mf, cls="design")
# the ImageNet example images are not redistributed in the public archive (kaggle_imnet_fog/imnet_examples.py rebuilds them)
_IMX = os.path.join(ROOT, "oct27/imnet-examples/output/imnet_examples.npz")
if os.path.exists(_IMX):
    _imx = __import__("numpy").load(_IMX)
    word("fig:examples: four of the six ImageNet v", "at four of the six $v$ of Section",
         len(_imx["v"]) == 4 and set(float(v) for v in _imx["v"]) <= set(_imv) and len(_imv) == 6, cls="design")
else:
    print("skipped: fig:examples: four of the six ImageNet v (imnet_examples.npz is not in this archive)")

word("introduction: the control's Bayes risk is flat before float32 rounding", "so the Bayes risk of the blurred images, before they are rounded to\n\\texttt{float32}, stays flat there",
     "images stored in \\texttt{float32} after blurring" in BODY
     and 'if family == "gauss_blur":' in src("kaggle_cifar10_c/cifar10_c_kaggle.py") and "gaussian_filter(imgs" in src("kaggle_cifar10_c/cifar10_c_kaggle.py"))
# =========================================================================== augmentation footnote (round 24)
_aug = src("kaggle_oct3_runner/runner.py")
_aug = _aug[_aug.index("def augment_batch"):_aug.index("def ", _aug.index("def augment_batch") + 10)]
word("augmentation footnote: why one crop per batch", "A per-sample crop built from one slice per image ran out of GPU\nmemory in long runs",
     "fragmentation" in _aug and "OOM" in _aug, cls="design")
word("augmentation footnote: the 200-epoch runs crop per sample", "The 200-epoch runs use per-sample crops and flips, drawn in a single\nindexing operation",
     "if FULL_BUDGET:" in _aug and "per-sample crop and flip in one indexing operation" in _aug, cls="design")
# =========================================================================== generated tables
with tempfile.TemporaryDirectory() as tmp:
    env = dict(os.environ, TABLES_OUT=tmp)
    out = subprocess.run([sys.executable, os.path.join(HERE, "make_tables.py")], env=env, capture_output=True, text=True)
    if out.returncode != 0:
        FAILS.append(f"make_tables.py failed: {out.stderr[-300:]}")
    for name in sorted(os.listdir(tmp)):
        new = open(os.path.join(tmp, name)).read()
        old_path = os.path.join(HERE, "tables", name)
        old = open(old_path).read() if os.path.exists(old_path) else None
        if new != old:
            FAILS.append(f"generated table {name} is stale: rerun paper/make_tables.py")
            continue
        PASSES += 1
        # cover the data rows of this table where it is inlined
        a = BODY.find(old)
        if a < 0:
            continue
        body = old[old.find(r"\midrule"):old.find(r"\bottomrule")]
        b0 = a + old.find(r"\midrule")
        SPANS.append((b0, b0 + len(body), "generated"))

# =========================================================================== training budgets
_budgets = {const("kaggle_oct3_runner/runner.py", r"^EPOCHS = (\d+)"), const("kaggle_oct3_runner/runner.py", r"^FULL_EPOCHS = (\d+)")}
for m in re.finditer(r"(?<![\w.])(\d+)(?=(?:\s+|-)epoch)", BODY):
    if float(m.group(1)) in _budgets:
        PASSES += 1
    else:
        FAILS.append(f"training budget {m.group(1)} epochs is not a budget used by the runner")
    SPANS.append((*m.span(1), "design"))

# =========================================================================== hedges restored in round 13
def _table_rows(label):
    at = BODY.find(f"\\label{{{label}}}")
    a, b = BODY.rfind(r"\begin{table}", 0, at), BODY.find(r"\end{table}", at)
    return "\n".join(l for l in BODY[a:b].split("\n") if "&" in l)
_ruled = _table_rows("tab:rules") + "\n" + _table_rows("tab:prereg")
_unruled = not re.search(r"factorial", _ruled, re.I) and not re.search(r"CIFAR-100[^\n]*blur|blur[^\n]*CIFAR-100", _ruled)
word("blur pair: the original comparison has no rule", "The blur pair was first found here",
     # the single-model rerun (21 October) was pre-specified; the original comparison was not
     not any("blur" in l.lower() and not l.startswith("Single-model blur pair") for l in _table_rows("tab:rules").split("\n"))
     and not any("blur" in l and "BN-adapt" in l for l in _table_rows("tab:prereg").split("\n")))
# round 21: "TENT prediction threshold (main text)" merged into "sweep threshold" (Appendix G states it once)
# (review 30) the threshold is stated once in Appendix F ("sweep threshold"); the outcome sentence keeps the verdict
word("sweep prediction (Appendix G)", "Some did, so the sweep's main prediction failed", sw["gauss_noise"]["gap_best"] > 0.01, cls="design")
word("TENT main prediction failed (main text)", "failed, and we withdrew the claim",
     bool(re.search(r"TENT sweep[^\n]*No configuration beats BN-adapt[^\n]*& Failed", _table_rows("tab:prereg"))))
# Adam (one step) against the sweep's best configuration, from the rows of Table 14
_swrows = [[float(x) for x in re.findall(r"& (0\.\d{4})", r)] for r in _table_rows("tab:sweep").split("\n") if len(re.findall(r"& (0\.\d{4})", r)) == 4]
word("appendix A: Adam close to the sweep's best", "which keeps the original step count and comes close to the\nsweep's best",
     len(_swrows) == 3 and all(abs(r[2] - r[3]) < 0.003 for r in _swrows), cls="design")
word("appendix A: TENT document required regenerated tables", "The TENT test document required the main tables to be regenerated\nwith the better configuration",
     "The main tables are regenerated with the better TENT configuration" in src("PREREG_v6_tent_hyperparams.md"), cls="design")
# round 23: the introduction's count of the four predictions moved to Appendix A (which states it in full)
word("Appendix A: four predictions written before their runs", "The four tests of Table~\\ref{tab:prereg} were each written down as a separate\ndocument before their runs",
     all(src(f) for f in ("PREREG_v3.md", "PREREG_v4_fog_ablation.md", "PREREG_v5_dann_lambda.md", "PREREG_v6_tent_hyperparams.md")), cls="design")
word("Appendix A: two failed, one held, one reclassified", "We first recorded the Wiener prediction as failed,\nbut we now record that first test as inconclusive",
     [m_.group(1).split()[0].rstrip(":.") for m_ in re.finditer(r"\n(?:Wiener|Fog ablation|DANN|TENT)[^&]*&[^&]*&\s*([^&]*?)\s*&", "\n" + _table_rows("tab:prereg"))]
     == ["First", "Failed", "Held", "Failed"])
_prereg_outcomes = [m_.group(1).split()[0].rstrip(":.") for m_ in re.finditer(r"\n(?:Wiener|Fog ablation|DANN|TENT)[^&]*&[^&]*&\s*([^&]*?)\s*&", "\n" + _table_rows("tab:prereg"))]
word("Appendix A: ImageNet result moved to the abstract's first evidence", "the rule placed the result in one clause of the abstract; after\nseeing it we made it the abstract's first piece of evidence. The test, its rule and its\noutcome are unchanged",
     "The abstract gets only one clause" in src("rules/2026-10-21_imagenet_and_single_blur.md").replace("\n  ", " ")
     and 0 <= (_m6.start() if (_m6 := re.search(r"six\s+pretrained\s+ImageNet\s+classifiers\s+with\s+batch\s+or\s+layer", BODY)) else -1) < BODY.find("On CIFAR-10, fog-trained"))
word("introduction: predictions and rules written before their runs", "The predictions and decision rules of Appendix~\\ref{app:prereg} were written before their runs",
     all(src(f) for f in ("PREREG_v3.md", "PREREG_v4_fog_ablation.md", "PREREG_v5_dann_lambda.md", "PREREG_v6_tent_hyperparams.md"))
     # the six rule documents the paper reports, by name, and no other rule document in rules/ (review 25)
     and sorted(f for f in os.listdir(os.path.join(ROOT, "rules")) if f != "README.md") == [
         "2026-10-02_matched_fog_pairs.md", "2026-10-05_cifar10c_padding.md", "2026-10-05_first_layer_padding.md",
         "2026-10-05_retraining_and_normalization.md", "2026-10-21_imagenet_and_single_blur.md",
         "2026-10-27_blur_full_budget.md"], cls="design")
# (review 28) "introduction: two predictions failed" became "introduction: prereg count" (counted from Table 6)
word("introduction: what is classical and what is new", "are classical;\nwhat is new here is to apply them along a corruption semigroup",
     "label{thm:certified}" in BODY and "hansen1974comparison" in BODY, cls="design")
# (review 30) the first test's grid and edge are stated in Appendix A only ("first test grid high", "first test best eps")
word("Wiener: first test at the edge, most modes attenuated", "Its best regularizer, $\\varepsilon = 10^{-4}$, sat\nat the edge of the grid searched",
     WF[1.0]["best_eps"] == min(float(e) for e in WF[1.0]["err_wiener"]) and min(hs["1.0"], hs["2.0"]) > 0.5)
word("Wiener: first recorded as failed, now inconclusive", "first\nrecorded as failed, it is now recorded as inconclusive",
     "We first recorded the Wiener prediction as failed" in BODY
     and bool(re.search(r"Wiener[^\n]*&[^&]*&\s*First test: not met at either; inconclusive", _table_rows("tab:prereg"))))
# "abstract: the CIFAR-10 blur comparison is exploratory" is now part of "abstract: confirmed by pre-specified single-model
# reruns" (review 25: two reruns; the check moved next to the other 27 October checks)
word("contribution: the CIFAR-10 blur comparison is exploratory", "In\nan exploratory comparison of two blurs that leave their 15-epoch frozen ResNet-18", _unruled)
word("abstract: the CIFAR-10 blur comparison is exploratory", "In an exploratory comparison\nconfirmed by pre-specified reruns, re-estimating", _unruled)
word("conclusion: the excess is visible, its avoidability is not", "frozen error alone does not show that this excess is avoidable",
     all(abs(r["t_drift"] - r["t_diffuse"]) > 0 and r["v"] > 0 for r in F("fjf_pairs")))
word("the Wiener witness is for the periodic implementation", "The witness below does the same for the periodic implementation of the\ncontrol",
     "fft" in src("kaggle_oct3_wiener/wiener_lfl.py").lower())
# (review 25) removed with their sentences: "recovered fractions: Wiener bound only for the periodic blur" (the
# 200-epoch witness now bounds the reflect-padded blur too) and "recovered fractions: SGD run, Adam fractions in
# Appendix G" (the main run is the Adam run); see "control fraction, witness" and "recovered fractions: the main
# run is the Adam run, as planned"
word("recovered fractions: the SGD run's fractions are in Appendix G", "In the SGD run they are",
     bool(re.search(r"In the SGD run they are", BODY)) and "label{tab:sgd-all}" in BODY)
# the list itself is in the caption of Table 7 ("rules caption: what had no rule"); the limitations point to it
# the limitations pointer to Table 7 was cut for space (review 17); each analysis without a rule says so where
# it first appears, and the caption of Table 7 lists them ("rules caption: what had no rule")
# (review 27) the caption's list of analyses without a rule left for the general sentence of Section 4.1; the
# DANN yardstick stays, because it was set after its runs and decides "no measurable edge"
word("rules caption: the DANN yardstick was set after its runs", "(English translations in the code archive, \\texttt{rules/}). The DANN yardstick of Online Appendix~\\ref{app:dann} is not among these rules; it was set after its runs.",
     _unruled and not re.search(r"cross-family|certificat|yardstick", _table_rows("tab:rules") + _table_rows("tab:prereg"), re.I))
# the run plan lists the factorial with what it would report (blur-factorial), but no pass/fail rule
_fact_plan = "**blur-factorial.**" in src("rules/2026-10-02_matched_fog_pairs.md") and _unruled
# (review 27) removed with their sentences, covered by the general sentence of Section 4.1 ("Section 4.1:
# every other analysis is exploratory"): "limitations: Table 7 lists the pre-specified tests", "factorial is
# exploratory", "factorial: no rule fixed in advance", "CIFAR-100 blur pair is exploratory"
word("Section 4.1: every other analysis is exploratory", "Tables~\\ref{tab:prereg} and~\\ref{tab:rules} list every\nprediction and decision rule fixed before its run, with its outcome; all other analyses\nare exploratory",
     _unruled, cls="design")
word("why the low-contrast member errs more is untested", "Why frozen batch normalization produces the gap, and why\non the lower-contrast member, remains untested. A plausible mechanism for the fog-trained\nmodels",
     all(_V[k]["d_raw_mean"] > 0 and F("matched_contrast")[k]["drift"] < F("matched_contrast")[k]["diffuse"] for _V in (_V0, _V1) for k in _outer2))
word("separate models: the contrast reading is untested", "One untested reading\nis that the drift model spreads",
     min(_sc["drift_matched"]) < min(_sc["diffuse_own"]))
word("recovered fractions are upper bounds here", "Because oracle slack makes\n$\\Delta_{\\text{frozen}}$ understate the true avoidable error $\\Delta^*_{\\text{frozen}}$,\nthe recovered fractions that the adaptation literature reports are upper bounds here", F("cert_all_pos") > 0 and min(cs) > 0)
word("control bound is conditional on a flat Bayes risk", "if the reflect-padded blur's Bayes risk is flat, slack\nadds at least",
     min(cs) > 0 and F("control_slack_t2_joint")[0] > 0)
word("Tiny-ImageNet: direction only", "so this replicates only the direction.",
     all(r["seeds"] == [1] for r in _tin) and all(r["d_raw_mean"] > 0 for r in _tin[:2]))
word("CIFAR-10-C: the explanation is untested", "One untested explanation is that CIFAR-10-C's contrast\ncorruption", set(F("bench_verdict").values()) == {"rejected"})
word("slack certified for the data as stored", "certified lower bounds for stored data", WL["2.0"]["f32_cost"] > 0 and min(WL["2.0"]["cert_slack_joint"]) > 0)
# =========================================================================== (review 30) the run table and the oracle-free checks
_E15 = [const(f, r"^EPOCHS = (\d+)") for f in (BN_SCRIPT, "kaggle_cifar10_c/cifar10_c_kaggle.py", "kaggle_tent_fixed/tent_fixed_kaggle.py",
                                               "kaggle_oct3_runner/runner.py", ABL_SCRIPT)]
design("runs: main run epochs", "TENT and EATA with Adam & @ &", const("kaggle_oct3_runner/runner.py", r"^EPOCHS = (\d+)"))
word("runs: SGD and earlier runs at the same budget", "repeated in the main run & 15 &", len(set(_E15)) == 1 and _E15[0] == 15, cls="design")
word("runs: earlier run at the same budget", "TENT and EATA with SGD & 15 & Online Appendix", len(set(_E15)) == 1 and _E15[0] == 15, cls="design")
design("runs: fog ablation epochs", "each on its own severity grid, and their oracles & @ &", const(ABL_SCRIPT, r"^EPOCHS = (\d+)"))
design("runs: separate matched models epochs", "over ranges matched in $v$, and their oracles & @ &", const("kaggle_oct3_runner/runner.py", r"^EPOCHS = (\d+)"))
design("runs: joint model epochs", "variants at @ epochs only & @, @ &", const("kaggle_oct3_runner/runner.py", r"^FULL_EPOCHS = (\d+)"),
       const("kaggle_oct3_runner/runner.py", r"^EPOCHS = (\d+)"), const("kaggle_oct3_runner/runner.py", r"^FULL_EPOCHS = (\d+)"))
design("runs: single-model blur epochs", "clean images and both blurs, and oracles & @, @ &", const(_O27, r"^EPOCHS = (\d+)"), const(_O27, r"^FULL_EPOCHS = (\d+)"))
word("discussion: the oracle-free witness is the one of the ImageNet section", "the lowest error on one member is a witness for the common Bayes risk",
     "the lowest diffusion-member error\nbounds it" in BODY and "label{sec:imnet}" in BODY)
# (review 30) removed with their sentences, the SGD run's values leaving the main text (Table sgd-all keeps the runs):
# "control slack against what BN-adapt leaves, SGD run", "control slack: about half in the SGD run",
# "control witness: larger against the SGD run's oracle" (its maximum stays in Limitations), and the SGD values
# of "blur pair ratio" (7.7) and of "fog-noise against run-to-run change" (0.0051, 0.0083)

# =========================================================================== JMLR author rules (jmlr.org/author-info.html)
# "an abstract that does not exceed 200 words" (mathematics counted as one word) and "a condensed running title of
# fifty (50) characters or less"
_abs = BODY[BODY.index("\\begin{abstract}") + 16:BODY.index("\\end{abstract}")]
_abs_words = len(re.sub(r"\$[^$]*\$", " M ", _abs).split())
_short = re.search(r"\\ShortHeadings\{([^}]*)\}", src("paper/main.tex"))
if _abs_words <= 200 and _short and len(_short.group(1)) <= 50:
    PASSES += 1
else:
    FAILS.append(f"JMLR rules: abstract {_abs_words} words (max 200), running title {len(_short.group(1)) if _short else '?'} characters (max 50)")

noted("JMLR rules: funding disclosure window", "support for this work in the 36 months",
      "jmlr.org/author-info.html asks for third-party funding or support during the last 36 months before submission")

# Online Appendices 1-3 (moved out of the paper for JMLR's 35-page guidance) and the code archive as Online Appendix 4
word("online appendices: numbered as JMLR asks", "Online Appendices 1--3 accompany the paper; Online Appendix 4 is the code archive",
     os.path.exists(_OA_PATH) and len(re.findall(r"\\section\{", _OAT)) == 3 and "\\renewcommand{\\thesection}{\\arabic{section}}" in _OAT,
     cls="design")
word("online appendices: the code archive is Online Appendix 4", "provided as Online Appendix~4",
     # run inside the archive (its README at the root) or in the working tree (the archive in submission/)
     any(os.path.exists(os.path.join(ROOT, d, "README.md")) and os.path.exists(os.path.join(ROOT, d, "paper", "facts.py"))
         for d in ("", "submission")), cls="design")

# =========================================================================== structural guard (review 27)
# Every sentence outside Tables 6 and 7 that calls something pre-specified (or written, fixed or designed before
# its run) is tied, by the hand-written map below, to rows of those tables. A new such sentence, or a map entry no
# longer in the text, fails; so does a map entry whose rows are not in the tables, and every table row needs a
# source document in PREREG_*.md or rules/.
_ALL = "*"   # a general statement about all pre-specified tests
_NA = "-"    # the word in another sense (an analytical prediction, prediction entropy, ...), listed so that new uses fail
PRESPEC_MAP = {
    # (review 28) the pattern now also catches "preceded", "required", "specified", "predicted", "the rule",
    # "test document" and "run plan"
    "matches the analytical prediction within": [_NA],
    "the part predicted by clean accuracy": [_NA],
    "minimize mean prediction entropy": [_NA],
    "too small to change predictions measurably": [_NA],
    "a deviation from the analytical prediction": [_NA],
    "(``predicted''), which the measured frozen": [_NA],
    "Each document named a main prediction": [_ALL],
    "although we had predicted it to be nearly reversible": ["Fog ablation"],
    "Neither prediction held.": ["Fog ablation"],
    "is rejected, as the test document specified": ["Fog ablation"],
    "the main numbers by a reporting rule fixed before the run": ["Trained with reflect padding"],
    "so the rule fixed before the runs calls the outcome mixed": ["Normalization"],
    "One seed cannot pass the rule": ["CIFAR-100 and Tiny-ImageNet"],
    "The rule of Section~\\ref{sec:fog-ablation} applies with two differences": ["Pretrained ImageNet models"],
    "the rule's floor is at most": ["Pretrained ImageNet models"],
    "the rule placed the result in one clause": ["Pretrained ImageNet models"],
    "A star marks a gap verified by the rule of Section": ["Pretrained ImageNet models"],
    "Parentheses mark pairs the rule skips": ["Pretrained ImageNet models"],
    "The rule is applied to frozen rows only": ["Pretrained ImageNet models"],
    "a star marks a pair passing the rule of Section": ["Matched fog pairs, CIFAR-10"],
    "as the run plan specified for this outcome": ["Single-model blur pair, 200 epochs"],
    "each rule still preceded its run": ["Joint model, 15 epochs", "Joint model, 200 epochs"],
    # (review 30) one sentence now also states the repeat's outcome
    "We first recorded the Wiener prediction as failed": ["Wiener (Sec.", "Wiener, like-for-like repeat"],
    "The TENT test document required the main tables": ["TENT sweep"],
    "As the plan required, this is the main run": ["TENT sweep"],
    "Some did, so the sweep's main prediction failed": ["TENT sweep"],
    "The secondary prediction, that $10^{-1}$": ["TENT sweep"],
    "No setting beats the oracle, as predicted": ["DANN $\\lambda_{\\max}$ sweep"],
    "a ratio confirmed by pre-specified single-model reruns": ["Single-model blur pair, 15 epochs", "Single-model blur pair, 200 epochs"],
    "In an exploratory comparison confirmed by pre-specified reruns": ["Single-model blur pair, 15 epochs", "Single-model blur pair, 200 epochs"],
    "confirmed by pre-specified single-model reruns, $7.4$": ["Single-model blur pair, 15 epochs", "Single-model blur pair, 200 epochs"],
    "our pre-specified rule calls the result mixed": ["Normalization"],
    "The predictions and decision rules of Appendix~\\ref{app:prereg} were written before their runs": [_ALL],
    "We call a prediction or decision rule \\emph{pre-specified}": [_ALL],
    "list every prediction and decision rule fixed before its run": [_ALL],
    "A pre-specified rerun (Table~\\ref{tab:rules}) with a single frozen model": ["Single-model blur pair, 15 epochs"],
    "did not meet the pre-specified prediction that the witness would beat the oracle": ["Wiener (Sec."],
    "The like-for-like repeat, designed before its run": ["Wiener, like-for-like repeat"],
    "The pre-specified prediction concerned $t = 1$ and $t = 2$": ["Wiener (Sec."],
    "Under our pre-specified rule (Table~\\ref{tab:rules}), a pair shows a verified gap": ["Matched fog pairs, CIFAR-10"],
    "We tested both under rules fixed before the runs": ["Trained with reflect padding", "Normalization"],
    "A pre-specified sweep predicted that no setting would beat BN-adapt": ["TENT sweep"],
    "In a pre-specified test (Table~\\ref{tab:rules}), six torchvision classifiers": ["Pretrained ImageNet models"],
    "were each written down as a separate document before their runs": [_ALL],
    "The pre-specified predictions for these regimes": ["Fog ablation"],
    "under a rule written before the runs, whether the matched-pair gap comes from": ["First-layer padding"],
    "(the pre-specified check allowed $0.04$": ["First-layer padding"],
    "By the rule fixed before the run, the hypothesis that reflect padding lowers": ["CIFAR-10-C padding"],
    "we pre-specified a sweep over $16$ configurations": ["TENT sweep"],
    "a pre-specified $\\lambda_{\\max}$ sweep did not close": ["DANN $\\lambda_{\\max}$ sweep"],
    "We pre-specified a sweep of the schedule's scale": ["DANN $\\lambda_{\\max}$ sweep"],
    "The rule, fixed before each run, calls the result replicating": ["Single-model blur pair, 15 epochs", "Single-model blur pair, 200 epochs",
                                                                     "Single-model blur pair, per-sample augmentation"],
}
# first words of a row -> (the document that fixed it, a phrase of that document naming the test); review 28
_R02, _R05 = "rules/2026-10-02_matched_fog_pairs.md", "rules/2026-10-05_retraining_and_normalization.md"
ROW_SOURCES = {
    "Wiener (Sec.": ("PREREG_v3.md", "retrained oracle at blur t="),
    "Fog ablation": ("PREREG_v4_fog_ablation.md", "recovery < 30%"),
    "DANN $\\lambda_{\\max}$ sweep": ("PREREG_v5_dann_lambda.md", "Delta_DANN(t) < 0.5 * Delta_frozen(t)"),
    "TENT sweep": ("PREREG_v6_tent_hyperparams.md", "by more than 0.01"),
    "Wiener, like-for-like repeat": (_R02, "**wiener-lfl.**"),
    "Matched fog pairs, CIFAR-10": (_R02, "**fog-common (R1)."),
    "Joint model, 15 epochs": (_R02, "**fog-joint (started"),
    "Joint model, 200 epochs": (_R02, "fog-joint-full"),
    "CIFAR-100 and Tiny-ImageNet": (_R02, "the same decision rule; chance error 0.99"),
    "First-layer padding": ("rules/2026-10-05_first_layer_padding.md", "zero padding"),
    "Trained with reflect padding": (_R05, "reflect"),
    "Normalization": (_R05, "GroupNorm"),
    "CIFAR-10-C padding": ("rules/2026-10-05_cifar10c_padding.md", "CIFAR-10-C"),
    "Pretrained ImageNet models": ("rules/2026-10-21_imagenet_and_single_blur.md", "Experiment 1: matched fog pairs on pretrained ImageNet models"),
    "Single-model blur pair, 15 epochs": ("rules/2026-10-21_imagenet_and_single_blur.md", "Experiment 3: the single-model blur pair"),
    "Single-model blur pair, 200 epochs": ("rules/2026-10-27_blur_full_budget.md", "blur_joint_full"),
    "Single-model blur pair, per-sample augmentation": ("rules/2026-10-27_blur_full_budget.md", "blur_joint_ps15"),
}
_pre_body = BODY
for _lab in ("tab:prereg", "tab:rules"):
    _i = _pre_body.index("\\label{" + _lab + "}")
    _a, _b = _pre_body.rfind("\\begin{table}", 0, _i), _pre_body.index("\\end{table}", _i)
    _pre_body = _pre_body[:_a] + _pre_body[_b:]
_pre_flat = re.sub(r"\s+", " ", _pre_body)
_PRESPEC = re.compile(r"pre-specified|before the runs?\b|before its runs?\b|before their runs?\b|fixed before|designed before|written before"
                      r"|preceded|required|specified|predict(?:ed|ions?)\b|the rule\b|test document|run plan", re.I)
_sentences = [x for x in re.split(r"(?<=[.;:])\s+(?=[A-Z\\(])", _pre_flat) if _PRESPEC.search(x)]
_rows = [l.strip() for l in (_table_rows("tab:prereg") + "\n" + _table_rows("tab:rules")).split("\n") if "&" in l]
_row_heads = [l.split("&")[0].strip() for l in _rows]
_bad = []
for _snt in _sentences:
    _hits = [k for k in PRESPEC_MAP if k in _snt]
    if len(_hits) != 1:
        _bad.append(f"sentence not tied to one map entry ({len(_hits)}): {_snt[:90]}")
for _k, _targets in PRESPEC_MAP.items():
    if not any(_k in _snt for _snt in _sentences):
        _bad.append(f"map entry not in the text: {_k[:70]}")
    for _t in _targets:
        if _t not in (_ALL, _NA) and not any(h.startswith(_t) for h in _row_heads):
            _bad.append(f"map entry {_k[:40]} points to no table row: {_t}")
for _h in _row_heads:
    if not _h or _h in ("Test", "Run"):          # continuation rows of a test (numbered predictions), headers
        continue
    _srcs = [fk for k, fk in ROW_SOURCES.items() if _h.startswith(k)]
    if len(_srcs) != 1 or not os.path.exists(os.path.join(ROOT, _srcs[0][0])) or _srcs[0][1] not in src(_srcs[0][0]):
        _bad.append(f"table row without one source document: {_h[:60]}")
if _bad:
    FAILS.extend("structural guard: " + b_ for b_ in _bad)
else:
    PASSES += 1

# =========================================================================== CHANGELOG.md (the corrections log)
# (review 27) the log left the paper (Appendix B) for CHANGELOG.md, unchanged in content; its checks run on that
# file, with the same check()/word() machinery, and its numbers are covered here, not in the paper's coverage scan
word("translated rules shipped", "English translations in the code archive, \\texttt{rules/}",
     all(os.path.exists(os.path.join(ROOT, "rules", f)) for f in ("2026-10-02_matched_fog_pairs.md", "2026-10-05_first_layer_padding.md",
         "2026-10-05_cifar10c_padding.md", "2026-10-05_retraining_and_normalization.md")), cls="design")
word("the paper points to the log", "A log of the corrections made during the study, with the results they changed, is in\n\\texttt{CHANGELOG.md} of the code archive",
     os.path.exists(os.path.join(ROOT, "CHANGELOG.md")), cls="design")
_PAPER_BODY, _PAPER_SPANS = BODY, SPANS
BODY, SPANS = src("CHANGELOG.md"), []
_LOG = BODY
noted("log: clipping range", "clipped to [@,@] after each application", "pre-correction clipping range; the clipping code was removed")
check("log: within-run BN-TENT", "as much as 0.0166 against at most @ within the SGD run", F("sgd_bn_tent_eata_spread_max"), rnd="up")
noted("log: superseded figure gap", "difference to as much as @ against", "the superseded cross-run figure; its inputs are no longer combined anywhere")
noted("log: superseded fog extrapolation", "grew\n   from @ to 0.0051", "the circular generator estimate that was replaced")
check("log: fog extrapolation now", "from 0.0021 to @.", abs(F("kt_fog_extrap_worst")))
word("log: mismatched horizons", "(4x against 2x)", abl["fog_drift@2.0"]["horizon"] == 4 and abl["fog_diffuse@2.0"]["horizon"] == 2)
noted("log: ratio 17", "ratio of\n   avoidable gaps of @", "from the mismatched-horizon comparison that was replaced")
check("log: matched ratio", "at matched horizons it is @ to @",
      abl["fog_drift@1.0"]["d_frozen"] / abl["fog_diffuse@2.0"]["d_frozen"], abl["fog_drift@2.0"]["d_frozen"] / abl["fog_diffuse@4.0"]["d_frozen"])
noted("log: first Wiener regularizer", "fixed regularizer of 10^-@", "the initial Wiener implementation, since replaced")
_W0 = {r["t"]: r for r in load("kaggle_wiener_test/output/wiener_test_results.jsonl")}
word("initial Wiener lost either way", "the witness\n   lost at the pre-specified severities in this implementation and in the first test",
     all(_W0[t]["err_wiener"] > W[str(t)]["oracle"] and W[str(t)]["best"] > W[str(t)]["oracle"] for t in (1.0, 2.0)))
word("log: SGD lr", "TENT and EATA under SGD at 10^-3 were", const(BN_SCRIPT, r"^TENT_LR = ([\de.-]+)") == 1e-3, cls="design")
check("log: saturated mean", "Its\n   logged mean was @ in every channel", F("tin_logged_mean"))
word("log: 2^24/N", "N_pix = 40,000*64*64 pixels per channel",
     (const("kaggle_tinyimagenet/tin_kaggle.py", r"^N_TRAIN_IMG = (\d+)"), const("kaggle_tinyimagenet/tin_kaggle.py", r"^IMG_SIZE = (\d+)")) == (40000, 64), cls="design")
word("log: mean equals 2^24/N", "exactly 2^24/N_pix", math.isclose(F("tin_logged_mean"), F("tin_2p24_over_N"), rel_tol=1e-6))
import numpy as np  # noqa: E402
word("log: sum saturates at 2^24", "stops\n   increasing once a sum reaches 2^24",
     np.float32(2 ** 24) + np.float32(0.5) == np.float32(2 ** 24) and np.float32(2 ** 24 - 1) + np.float32(0.5) != np.float32(2 ** 24 - 1))
check("log: gain cap", "never exceeds @ and the regularizer", F("wiener_gain_cap", "0.0001"))
word("log: repeat grid", "with the grid extended to 10^-14", min(LFL_GRID) == 1e-14, cls="design")
check("log: heat DANN third run", "the variation reaches\n   @, and DANN's advantage is at most @.", F("yardstick"), F("dann_heat_ahead_max"), rnd="up")
check("log: V1 within V0", "keeps the frozen gap, within @ of the zero-padded", _V1V0, rnd="up")
word("log: V1-V0 difference comparable to the seed spread", "comparable to the seed-to-seed spread", _V1V0_cmp)
check("log: batch order, first BN-adapt clean error", "BN-adapt's clean\n    error in the first EfficientNet-B0 run was @", _IMF["efficientnet_b0"]["clean_bnadapt"])
check("log: batch order, rerun reproduces frozen gaps", "which the rerun reproduced (the largest change in a gap was @)", F("imnet_r2_max_gap_change"))
design("log: batch order, batch and classes", "so each batch of @ held @ classes",
       const(_IMS, r"^BATCH = (\d+)"), const(_IMS, r"^BATCH = (\d+)") / const(_IMS, r"^PER_CLASS = (\d+)"))
word("log: batch order, Swin-T ran with the shuffle", "Swin-T was submitted after the shuffle was added",
     "randperm" in _swin and all("randperm" not in src(f"oct21/imnet-fog-{d}/imnet_fog.py") for d in _first_dirs))
word("log: ImageNet partly widened the scope", "Later a pre-specified test on pretrained ImageNet models partly widened it",
     F("imnet_H1") and not F("imnet_H2"))
noted("log: old omega", "quoted at omega^2 = @, outside the 32x32 grid", "the value the earlier text quoted, outside the grid")
check("log: omega max", "(largest omega^2 = @)", F("heat_omega2_max"))
check("log: main run", "following the plan moved the blur ratio from @ to @, the Delta_frozen\n    ratio from @ to @, the control's slack bound from @ to @, and the\n    certified fog and noise oracle runs from @ to @",
      F("sgd_blur_ratio_bn"), F("blur_ratio_bn"),
      (F("sgd_gauss_blur_t2_frozen") - F("sgd_gauss_blur_t2_oracle")) / (F("sgd_blur_heat_t2_frozen") - F("sgd_blur_heat_t2_oracle")), _gd / _gh,
      F("sgd_control_slack_t2_joint")[0], F("control_slack_t2_joint")[0], F("sgd_cert_all_pos"), F("cert_all_pos"),
      rnd=[None, None, None, None, "down", "down", None, None])
word("log: drafts kept the SGD run against the run plan", "Drafts kept the SGD run as the main run against the run plan",
     "**adam-main.**" in src("rules/2026-10-02_matched_fog_pairs.md"))
# every number of the log is accounted for
_log_nums = [m_ for m_ in re.finditer(r"(?<![\w.^-])\d+(?:[.,]\d+)*", _LOG)]
_log_cov = [m_ for m_ in _log_nums if not any(a_ <= m_.start() < b_ for a_, b_, _ in SPANS)]
# list numbers, headings and the move date are structure, not results
_log_cov = [m_ for m_ in _log_cov if not re.match(r"\s*\.\s", _LOG[m_.end():m_.end() + 2]) and m_.group() not in ("1", "2026", "0")]
BODY, SPANS = _PAPER_BODY, _PAPER_SPANS
for m_ in _log_cov:
    FAILS.append(f"CHANGELOG.md: number with no check: {m_.group()} ...{_LOG[max(0, m_.start() - 30):m_.end() + 20]!r}")
PASSES += not _log_cov

# =========================================================================== severity values
SEVERITIES = set()
for path in ["kill_test_results.jsonl", "kill_test_asym_results.jsonl", "kill_test_fog_results.jsonl"]:
    SEVERITIES |= {r["t"] for r in load(path)}
SEVERITIES |= {t for f, t in R_} | {float(k.split("@")[1]) for k in abl} | set(WF) | set(FX)
SEVERITIES |= {0.05 + 0.05, 0.25 + 0.25, 0.5 + 0.5}
for m in re.finditer(r"\$t\s*(?:=|\\le|\\ge|\{=\})\s*((?:\d+(?:\.\d+)?)(?:\s*(?:,|\\to|\+)\s*\d+(?:\.\d+)?)*)\$", BODY):
    vals = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", m.group(1))]
    for v in vals:
        if v in SEVERITIES or any(math.isclose(v, s) for s in SEVERITIES):
            PASSES += 1
        else:
            FAILS.append(f"severity t = {v} does not occur in any result file  ...{BODY[m.start():m.end() + 10]!r}")
    SPANS.append((m.start(1), m.end(1), "severity"))
for m in re.finditer(r"\$t=(\d+(?:\.\d+)?)\$", BODY):     # table headers and captions, t=1
    SPANS.append((*m.span(1), "severity"))
    if float(m.group(1)) not in SEVERITIES:
        FAILS.append(f"severity t={m.group(1)} not in the data")
for m in re.finditer(r"\$t\s*\\to\s*0\.5\$|\$t\\to\\infty\$", BODY):
    pass
for m in re.finditer(r"(\$t\s*=\s*0\.25\$,\s*\$0\.5\$\s*and\s*\$1\$)|(\$t = 0\.1\$ or \$0\.2\$)|(\$t=1\$ and \$t=2\$)", BODY):
    SPANS.append((*m.span(), "severity"))

# =========================================================================== coverage
TOKEN = re.compile(r"(?P<sci>\d+(?:\.\d+)?\\times\s*10\^\{-?\d+\})|(?P<pow>(?<![\d.])\d+\^\{-?\d+\})"
                   r"|(?P<num>(?<![\w.\\{-])-?\d+(?:\{,\}\d{3})*(?:\.\d+)?|(?<=\{)\d+(?:\.\d+)?(?=\}))")
SKIP_BEFORE = re.compile(r"(\\(?:label|ref|cite\w*|begin|end|includegraphics|input|cmidrule\(lr\)|multicolumn|setlength\{\\tabcolsep\}|renewcommand\{\\arraystretch\}|item)\{?[^}$]*$"
                         r"|ResNet-$|CIFAR-$|CIFAR-10-$|Tiny-$|\\texttt\{[\d.]*$|L\{$|\\addlinespace\[$)")
SKIP_AFTER = re.compile(r"^(\\linewidth|pt\}|\}\{c\}|-\d)")
MATH = [m.span() for m in re.finditer(r"\$[^$]+\$|\\\[.*?\\\]|\\begin\{equation\}.*?\\end\{equation\}"
                                      r"|\\begin\{(?:proposition|corollary)\}.*?\\end\{(?:proposition|corollary)\}", BODY, re.S)]


def in_math(a):
    return any(x <= a < y for x, y in MATH)


def is_formula(a, b, txt):
    """An integer coefficient inside a formula: next to a variable, an operator or an
    exponent, as in 2t, 2\\omega^2, (1 - e^{...}), 2a, e^{2at}."""
    if re.match(r"^\(\d\)$", BODY[a - 1:b + 1]) and not in_math(a):
        return True                      # an enumeration label, (1) (2) (3)
    if not in_math(a) or "." in txt:
        return False
    if re.match(r"^\\times", BODY[b:b + 6]) or BODY[b:b + 2] == "\\%":
        return False                     # 4\times or 97\%: a value, not a coefficient
    if txt == "0":
        return True                      # zero in a formula or a definition (Sigma = 0, t >= 0)
    before, after = BODY[max(0, a - 2):a], BODY[b:b + 2]
    if re.match(r"^\s*(\$|,|\\,|\)\$)", after) and re.search(r"=\s*$", BODY[max(0, a - 3):a]):
        return False                     # "x = 3$": a stated value, not a coefficient
    return bool(re.match(r"^[A-Za-z\\(/^_]", after) or re.search(r"[\^_{(/]$|[-+]\s?$", before)
                or re.match(r"^\s?[-+/)]", after))


counts = {}
uncovered = []
covered = sorted(SPANS)
for m in TOKEN.finditer(BODY):
    a, b = m.span()
    if SKIP_BEFORE.search(BODY[max(0, a - 50):a]) or SKIP_AFTER.match(BODY[b:b + 10]):
        continue
    cls = next((c for x, y, c in covered if x <= a and b <= y), None)
    if cls is None and is_formula(a, b, m.group(0)):
        cls = "formula"
    if cls is None:
        uncovered.append((m.group(0), BODY[max(0, a - 40):b + 20].replace("\n", " ")))
        cls = "UNCOVERED"
    counts[cls] = counts.get(cls, 0) + 1

total = sum(counts.values())
print(f"{PASSES} checks passed, {len(FAILS)} failed")
for f in FAILS:
    print("  FAIL", f)
print(f"\ncoverage: {total} numeric tokens in the text (tables and captions included)")
for c in ("claim", "table", "generated", "design", "severity", "formula", "noted", "UNCOVERED"):
    print(f"  {c:<10} {counts.get(c, 0):>5}")
if uncovered:
    print("\nnumbers in no class:")
    for txt, ctx in uncovered:
        print(f"  {txt:>14}   ...{ctx}...")
print("\nnoted by hand (not reproducible from any current file):")
for label, reason in NOTED:
    print(f"  {label}: {reason}")
if "--formulas" in sys.argv:
    print("\nformula tokens:")
    for m in TOKEN.finditer(BODY):
        a, b = m.span()
        if not any(x <= a and b <= y for x, y, c in covered) and is_formula(a, b, m.group(0)):
            print(f"  {m.group(0):>4}   ...{BODY[max(0, a - 25):b + 15]!r}")
sys.exit(1 if FAILS or uncovered else 0)

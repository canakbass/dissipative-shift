"""Paper figures. Okabe-Ito colorblind-safe palette, no personal paths in output.
Uses the corrected (v2fix) corruption code results: unclipped Gaussian noise,
Ornstein-Uhlenbeck fog (genuinely information-losing, not the invertible affine
map of the first draft)."""
import json
import os
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito palette
C_ORACLE = "#000000"
C_FROZEN = "#D55E00"
C_BNADAPT = "#56B4E9"
C_TENT = "#0072B2"
C_EATA = "#009E73"
C_DANN = "#CC79A7"

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.3,
    "figure.dpi": 300,
})

BASE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.makedirs(f"{BASE}/paper/figures", exist_ok=True)

# ---------- Figure 1a: kill-test (Gaussian noise / heat semigroup) ----------
kt = [json.loads(l) for l in open(f"{BASE}/kill_test_results.jsonl")]
ts = [r["t"] for r in kt]
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.3))
ax = axes[0]
ax.plot(ts, [r["r_star_closed"] for r in kt], color=C_ORACLE, label=r"$R^*(t)$ (closed form)")
ax.plot(ts, [r["r_star_extrapolated"] for r in kt], color=C_TENT, linestyle="--", label=r"$\hat{R}^*(t)$ (extrapolated)")
ax.plot(ts, [r["r_model"] for r in kt], color=C_FROZEN, marker="o", markersize=2.5, linestyle=":", label=r"frozen classifier")
ax.axvline(0.2, color="gray", linewidth=0.6, linestyle=":")
ax.set_xlabel(r"severity $t$")
ax.set_ylabel("error")
ax.legend(frameon=False, loc="lower right", fontsize=6.5)
ax.set_title("(a) heat semigroup (noise)")

ax = axes[1]
ax.axhline(0, color="gray", linewidth=0.6)
ax.plot(ts, [r["delta"] for r in kt], color=C_FROZEN, marker="o", markersize=2.5)
ax.axvline(0.2, color="gray", linewidth=0.6, linestyle=":")
ax.set_xlabel(r"severity $t$")
ax.set_ylabel(r"$\Delta(t)$")
ax.set_title("(b) waste of the frozen classifier")
fig.tight_layout()
fig.savefig(f"{BASE}/paper/figures/fig_killtest.pdf")
print("fig_killtest.pdf written")

# ---------- Figure 1b: kill-test fog (OU semigroup) ----------
kf = [json.loads(l) for l in open(f"{BASE}/kill_test_fog_results.jsonl")]
tsf = [r["t"] for r in kf]
fig, ax = plt.subplots(1, 1, figsize=(3.3, 2.3))
ax.plot(tsf, [r["r_star_closed"] for r in kf], color=C_ORACLE, label=r"$R^*(t)$ closed form")
ax.plot(tsf, [r["r_star_extrapolated"] for r in kf], color=C_TENT, linestyle="--", label=r"$\hat{R}^*(t)$ extrapolated")
ax.axhline(0.5, color="gray", linewidth=0.5, linestyle=":")
ax.axvline(0.2, color="gray", linewidth=0.6, linestyle=":")
ax.set_xlabel(r"severity $t$")
ax.set_ylabel("Bayes risk")
ax.set_title("Ornstein-Uhlenbeck fog")
ax.legend(frameon=False, loc="lower right", fontsize=6.5)
fig.tight_layout()
fig.savefig(f"{BASE}/paper/figures/fig_killtest_fog.pdf")
print("fig_killtest_fog.pdf written")

# ---------- Figure 2: CIFAR-10-C main result (corrected corruptions) ----------
# Oracle, frozen, bnadapt, tent and eata all come from the main run (TENT and EATA with
# Adam at 1e-3, one step per batch: oct3/adam-main for the blurs and fog, kaggle_tent_fixed
# for noise), which computes all five from a single frozen model. The figure once took
# oracle/frozen/tent/eata from the v2fix run and bnadapt from a different one; that mixture
# inflated the BN-TENT gap to as much as 0.0166, against at most 0.0049 within a single run.
import glob
bn_rows = []
for p in sorted(glob.glob(f"{BASE}/oct3/adam-main-s[0-9]/output/cifar10_c_results_adam_main_seed*.jsonl")) + \
        [f"{BASE}/kaggle_tent_fixed_s{s}/output/cifar10_c_results_tentfixed_seed{s}.jsonl" for s in (1, 2, 3)]:
    for l in open(p):
        r = json.loads(l)
        r["family"] = {"blurfft_s15_a01": "blur_heat"}.get(r["family"], r["family"])
        bn_rows.append(r)
rows = bn_rows  # oracle/frozen/tent/eata are read from these same rows

# DANN has its own run, and that run does not retrain an oracle, so the DANN curve
# necessarily comes from a separate run. The caption says so.
dann_rows = []
for seed in [1, 2, 3]:
    dann_rows += [json.loads(l) for l in open(f"{BASE}/kaggle_cifar10_c_dann/output_seed{seed}_v2fix/cifar10_c_results_dann_seed{seed}_v2fix.jsonl")]

bh_dann = {1: "kaggle_cifar10_c_dann_blurheat/output_seed1",
           2: "kaggle_dann_blurheat_s2/output_seed2",
           3: "kaggle_dann_blurheat_s3/output_seed3"}
for seed, d in bh_dann.items():
    p = f"{BASE}/{d}/cifar10_c_results_dann_blurheat_seed{seed}.jsonl"
    if os.path.exists(p):
        dann_rows += [json.loads(l) for l in open(p)]
    else:
        print(f"WARNING (figure): DANN blur_heat seed{seed} missing")

by_key = defaultdict(lambda: defaultdict(list))
for r in rows:
    k = (r["family"], r["t"])
    by_key[k]["oracle"].append(r["err_oracle"])
    by_key[k]["frozen"].append(r["err_frozen"])
    by_key[k]["tent"].append(r["err_tent"])
    by_key[k]["eata"].append(r["err_eata"])
for r in dann_rows:
    k = (r["family"], r["t"])
    by_key[k]["dann"].append(r["err_dann"])
for r in bn_rows:
    k = (r["family"], r["t"])
    by_key[k]["bnadapt"].append(r["err_bnadapt"])

train_ts = {
    "gauss_noise": {0.0, 0.005, 0.01},
    "blur_heat": {0.0, 0.05, 0.1},
    "gauss_blur": {0.0, 0.05, 0.1},
    "fog_beer_lambert": {0.0, 0.1, 0.25},
}
titles = {
    "gauss_noise": "(a) Gaussian noise",
    "blur_heat": "(b) Heat-equation blur",
    "fog_beer_lambert": "(c) Ornstein-Uhlenbeck fog",
    "gauss_blur": "(d) Deterministic blur\n(reversible control)",
}
PANELS = ["gauss_noise", "blur_heat", "fog_beer_lambert", "gauss_blur"]

fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.7), sharey=True)
for ax, fam in zip(axes, PANELS):
    ks = sorted([k for k in by_key if k[0] == fam], key=lambda k: k[1])
    ts = [k[1] for k in ks]
    for name, color, marker in [
        ("oracle", C_ORACLE, "o"), ("frozen", C_FROZEN, "s"), ("bnadapt", C_BNADAPT, "P"),
        ("tent", C_TENT, "^"), ("eata", C_EATA, "v"), ("dann", C_DANN, "D"),
    ]:
        means = [st.mean(by_key[k][name]) for k in ks]
        stds = [st.stdev(by_key[k][name]) if len(by_key[k][name]) > 1 else 0.0 for k in ks]
        label = {"oracle": "Oracle", "frozen": "Frozen", "bnadapt": "BN-adapt"}.get(name, name.upper())
        ax.plot(ts, means, color=color, marker=marker, markersize=2.8, label=label)
        lo = [m - s for m, s in zip(means, stds)]
        hi = [m + s for m, s in zip(means, stds)]
        ax.fill_between(ts, lo, hi, color=color, alpha=0.12, linewidth=0)
    max_train_t = max(train_ts[fam])
    ax.axvline(max_train_t, color="gray", linewidth=0.6, linestyle=":")
    ax.set_xlabel(r"severity $t$")
    ax.set_title(titles[fam])
axes[0].set_ylabel("test error")
axes[0].legend(frameon=False, loc="upper left", ncol=1, fontsize=6.5)
fig.tight_layout()
fig.savefig(f"{BASE}/paper/figures/fig_cifar_main.pdf")
print("fig_cifar_main.pdf written")


# ---------- Example images (fig:examples) ----------
# The corruptions are the run code itself: corrupt(), fog_invert() and their constants are read
# from kaggle_oct3_runner/runner.py and executed here, so the figure cannot drift from the runs.
import ast
import pickle

import numpy as np
from scipy.ndimage import gaussian_filter

_RUNNER = f"{BASE}/kaggle_oct3_runner/runner.py"
_tree = ast.parse(open(_RUNNER).read())
_want_fn = {"corrupt", "fog_invert", "fog_v", "fog_t_for_v"}
_want_const = {"FOG_SIGMA", "FOG_PARAMS", "BLUR_FFT_PARAMS"}
_nodes = [n for n in _tree.body
          if (isinstance(n, ast.FunctionDef) and n.name in _want_fn)
          or (isinstance(n, ast.Assign) and {t.id for t in n.targets if isinstance(t, ast.Name)} & _want_const)]
_ns = {"np": np, "math": __import__("math"), "gaussian_filter": gaussian_filter}
exec(compile(ast.Module(body=_nodes, type_ignores=[]), _RUNNER, "exec"), _ns)
assert _want_fn | _want_const <= set(_ns)
corrupt, fog_invert, fog_t_for_v = _ns["corrupt"], _ns["fog_invert"], _ns["fog_t_for_v"]

_IMG = 0          # first CIFAR-10 test image
_SEED = 0         # one noise draw, shared by the two members of a pair
_tb = pickle.load(open(f"{BASE}/data/cifar-10-batches-py/test_batch", "rb"), encoding="bytes")
_x0 = (_tb[b"data"][_IMG].reshape(1, 3, 32, 32).astype(np.float32) / 255.0)


def _show(ax, x):
    """x: (3, H, W) float; shown clipped to [0, 1] (the corruptions themselves are unclipped)"""
    ax.imshow(np.clip(np.transpose(x, (1, 2, 0)).astype(np.float32), 0, 1), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)


# per family: clean, the largest training severity and two held-out severities of the main run
_FAM_ROWS = [("gauss_noise", "noise", [0.0, 0.01, 0.05, 0.2]),
             ("blurfft_s15_a01", "heat blur", [0.0, 0.1, 0.5, 2.0]),
             ("gauss_blur", "det. blur", [0.0, 0.1, 0.5, 2.0]),
             ("fog_beer_lambert", "OU fog", [0.0, 0.25, 1.0, 4.0])]
_PAIR_V = [r["v"] for r in sorted(json.load(open(f"{BASE}/paper/facts.json"))["fjf_pairs"], key=lambda r: r["v"])]
_IMX = f"{BASE}/oct27/imnet-examples/output/imnet_examples.npz"
if not os.path.exists(_IMX):
    # ImageNet validation images are not redistributed; kaggle_imnet_fog/imnet_examples.py rebuilds this file
    raise SystemExit(f"{_IMX} is missing: run kaggle_imnet_fog/imnet_examples.py on the ImageNet validation set first")
_im = np.load(_IMX)
_IM_V = [float(v) for v in _im["v"]]

fig = plt.figure(figsize=(6.5, 2.75))
gs = fig.add_gridspec(1, 3, width_ratios=[4, 4, 4], wspace=0.12, left=0.075, right=0.995, top=0.86, bottom=0.02)
# (a) the four families on CIFAR-10
g = gs[0].subgridspec(4, 4, wspace=0.04, hspace=0.04)
for i, (fam, name, ts_) in enumerate(_FAM_ROWS):
    for j, t in enumerate(ts_):
        ax = fig.add_subplot(g[i, j])
        _show(ax, corrupt(_x0, t, fam, np.random.default_rng(_SEED))[0])
        if j == 0:
            ax.set_ylabel(name, fontsize=6.5)
        ax.set_title(f"$t={t:g}$", fontsize=6, pad=1.5)
fig.text(0.075, 0.95, "(a) four families, CIFAR-10", fontsize=7.5, ha="left")
# (b) matched fog pairs on CIFAR-10: both members with one noise draw, and both mapped back
g = gs[1].subgridspec(4, 4, wspace=0.04, hspace=0.04)
_rows_b = ["drift", "diffusion", "drift, $L_t^{-1}$", "diffusion, $L_t^{-1}$"]
for j, v in enumerate(_PAIR_V):
    members = {}
    for fam in ("fog_drift", "fog_diffuse"):
        t = fog_t_for_v(fam, v)
        x = corrupt(_x0, t, fam, np.random.default_rng(_SEED))
        members[fam] = (x, fog_invert(x, t, fam))
    # Proposition 1: with one noise draw the mapped-back members coincide
    assert np.allclose(members["fog_drift"][1], members["fog_diffuse"][1], atol=1e-3)
    for i, img in enumerate([members["fog_drift"][0], members["fog_diffuse"][0],
                             members["fog_drift"][1], members["fog_diffuse"][1]]):
        ax = fig.add_subplot(g[i, j])
        _show(ax, img[0])
        if j == 0:
            ax.set_ylabel(_rows_b[i], fontsize=6.5)
        if i == 0:
            ax.set_title(f"$v={v:.3f}$", fontsize=6, pad=1.5)
fig.text(0.4, 0.95, "(b) matched fog pairs, CIFAR-10", fontsize=7.5, ha="left")
# (c) matched fog pairs on ImageNet (one of the archived images; the same noise draw for both members)
g = gs[2].subgridspec(4, 4, wspace=0.04, hspace=0.04)   # same cell size as (a) and (b); the last row stays empty
_rows_c = ["drift", "diffusion", "mapped back"]
for j, v in enumerate(_IM_V):
    key = f"{v:g}"
    assert np.allclose(_im[f"drift_v{key}_inv"].astype(np.float32), _im[f"diffuse_v{key}_inv"].astype(np.float32), atol=1e-2)
    for i, img in enumerate([_im[f"drift_v{key}"][0], _im[f"diffuse_v{key}"][0], _im[f"drift_v{key}_inv"][0]]):
        ax = fig.add_subplot(g[i, j])
        _show(ax, img)
        if j == 0:
            ax.set_ylabel(_rows_c[i], fontsize=6.5)
        if i == 0:
            ax.set_title(f"$v={v:g}$", fontsize=6, pad=1.5)
fig.text(0.725, 0.95, "(c) matched fog pairs, ImageNet", fontsize=7.5, ha="left")
fig.savefig(f"{BASE}/paper/figures/fig_examples.pdf")
print("fig_examples.pdf written")

# ---------- Matched pairs: gap against v (fig:pairs) ----------
F_ = json.load(open(f"{BASE}/paper/facts.json"))
_series = [("fjf_pairs", "BN, zero padding (200 ep.)", "#D55E00", "o", "-"),
           ("fjr_pairs", "BN, reflect padding (200 ep.)", "#E69F00", "s", "-"),
           ("fjgn_pairs", "GroupNorm (200 ep.)", "#0072B2", "^", "--"),
           ("fjln_pairs", "layer norm. (200 ep.)", "#56B4E9", "v", "--"),
           ("fjstd_pairs", "per-image standardized (200 ep.)", "#009E73", "D", ":"),
           ("fc_pairs", "separate models (15 ep.)", "#000000", "x", "-.")]
_vtrain = F_["abl_v_train_max"]["fog_diffuse"]
fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.75), gridspec_kw=dict(width_ratios=[1.5, 0.75, 1.5], wspace=0.45))
ax = axs[0]
ax.axvspan(0.03, _vtrain * 1.08, color="0.92", lw=0)
ax.axhline(0, color="gray", lw=0.6)
for k, name, col, mk, ls in _series:
    rows = sorted(F_[k], key=lambda r: r["v"])
    vals = [(r["matched"] if k == "fc_pairs" else r) for r in rows]
    vs_ = [r["v"] for r in rows]
    ax.plot(vs_, [q["d_raw_mean"] for q in vals], color=col, ls=ls, marker=mk, ms=3.2, lw=1.0, label=name, zorder=3)
    for v_, q in zip(vs_, vals):
        ax.scatter([v_] * len(q["d_raw"]), q["d_raw"], color=col, s=3, alpha=0.45, lw=0, zorder=2)
_outer = sorted(r["v"] for r in F_["fjf_pairs"])[-2:]
for v_ in _outer:
    ax.axvline(v_, color="gray", lw=0.5, ls=":")
ax.set_xscale("log"); ax.set_xticks(_PAIR_V); ax.set_xticklabels([f"{v:.3f}" for v in _PAIR_V])
ax.minorticks_off()
ax.text(0.0325, 0.125, "training\nrange", fontsize=5.5, color="0.35", va="top")
ax.set_xlabel(r"equivalent variance $v$"); ax.set_ylabel("error gap, drift $-$ diffusion")
ax.set_title("(a) CIFAR-10, frozen models", fontsize=7.5)
ax.legend(frameon=False, fontsize=5.3, loc="upper center", bbox_to_anchor=(0.62, -0.25), ncol=2, columnspacing=0.8)
# oracle errors on the two members (separate 15-epoch oracles)
ax = axs[1]
rows = sorted(F_["fc_pairs"], key=lambda r: r["v"])
ax.plot([r["v"] for r in rows], [r["oracle_drift"] for r in rows], color="#D55E00", marker="o", ms=3, lw=1.0, label="drift")
ax.plot([r["v"] for r in rows], [r["oracle_diffuse"] for r in rows], color="#0072B2", marker="s", ms=3, lw=1.0, ls="--", label="diffusion")
ax.set_xscale("log"); ax.set_xticks(_PAIR_V); ax.set_xticklabels([f"{v:.2f}".lstrip("0") for v in _PAIR_V], fontsize=6.5)
ax.minorticks_off()
ax.set_xlabel(r"$v$"); ax.set_ylabel("oracle error")
ax.set_title("(b) oracles", fontsize=7.5)
ax.legend(frameon=False, fontsize=5.5, loc="upper left")
# (c) ImageNet
ax = axs[2]
_IMS = [("resnet50_v1", "ResNet-50 V1", "#D55E00", "o", "-"), ("resnet50_v2", "ResNet-50 V2", "#E69F00", "s", "-"),
        ("efficientnet_b0", "EfficientNet-B0", "#CC79A7", "D", "-"),
        ("vit_b_16", "ViT-B/16", "#0072B2", "^", "--"), ("convnext_tiny", "ConvNeXt-T", "#56B4E9", "v", "--"),
        ("swin_t", "Swin-T", "#009E73", "P", "--")]
IMF_ = F_["imnet_first"]
assert {m for m, *_ in _IMS} == set(IMF_)
ax.axhline(0, color="gray", lw=0.6)
for m, name, col, mk, ls in _IMS:
    pr = IMF_[m]["pairs"]
    ax.plot([p["v"] for p in pr], [p["gap"] for p in pr], color=col, ls=ls, lw=1.0, label=name, zorder=3)
    for p in pr:
        ax.plot([p["v"]], [p["gap"]], marker=mk, color=col, mfc=col if p["informative"] else "white", mec=col,
                ms=3.4, mew=0.8, ls="none", zorder=4)
for m, *_ in _IMS:
    for v_ in F_["imnet_negative"][m]:
        g_ = [p["gap"] for p in IMF_[m]["pairs"] if p["v"] == v_][0]
        ax.annotate("verified negative", (v_, g_), xytext=(-5, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=5.5)
_imv = [p["v"] for p in IMF_["resnet50_v1"]["pairs"]]
ax.set_xscale("log"); ax.set_xticks(_imv); ax.set_xticklabels([f"{v:g}".lstrip("0") for v in _imv], fontsize=6.2)
ax.minorticks_off()
ax.set_xlabel(r"equivalent variance $v$"); ax.set_ylabel("error gap, drift $-$ diffusion")
ax.set_title("(c) ImageNet, pretrained", fontsize=7.5)
ax.legend(frameon=False, fontsize=5.3, loc="upper left", ncol=2, columnspacing=0.8)
fig.subplots_adjust(left=0.09, right=0.995, top=0.92, bottom=0.36)
fig.savefig(f"{BASE}/paper/figures/fig_pairs.pdf")
print("fig_pairs.pdf written")

# ---------- ImageNet: the two members of a matched pair rank the models differently (fig:rank) ----------
# Same models, colours and markers as panel (c) of fig:pairs; batch-normalized models solid, layer-normalized dashed
_RK = F_["imnet_rank"]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 2.35), gridspec_kw=dict(width_ratios=[1.0, 1.15]))
_vs = [float(v) for v in _RK]
for v, r in zip(_vs, _RK.values()):
    full = r["n"] == 6
    lo, hi = min(r["tau_seeds"]), max(r["tau_seeds"])
    ax.errorbar([v], [r["tau"]], yerr=[[r["tau"] - lo], [hi - r["tau"]]], fmt="o", color="black", ms=4,
                mfc="black" if full else "white", capsize=2, lw=0.8)
ax.plot([v for v, r in zip(_vs, _RK.values()) if r["n"] == 6], [r["tau"] for r in _RK.values() if r["n"] == 6],
        color="black", lw=0.8)
ax.axhline(0, color="gray", lw=0.5, ls=":")
_v3 = [v for v, r in zip(_vs, _RK.values()) if r["n"] < 6]
for v in _v3:
    ax.annotate(f"{_RK[f'{v}']['n']} models", (v, _RK[f"{v}"]["tau"]), textcoords="offset points", xytext=(-8, -13),
                fontsize=6.5, ha="center")
ax.set_xscale("log")
ax.set_xticks(_vs)
ax.set_xticklabels([f"{v:g}" for v in _vs], fontsize=6.5, rotation=35)
ax.minorticks_off()
ax.set_ylim(-0.6, 1.1)
ax.set_xlabel(r"equivalent variance $v$")
ax.set_ylabel(r"Kendall $\tau$ (drift vs. diffusion)")
ax.set_title("(a) agreement of the two rankings", fontsize=7.5)
_r42 = _RK["0.042"]
_lab = {m: (lab, c, mk, ls) for m, lab, c, mk, ls in _IMS}
for m in _r42["models"]:
    lab, c, mk, ls = _lab[m]
    y0, y1 = _r42["err_diffuse"][m], _r42["err_drift"][m]
    bx.plot([0, 1], [y0, y1], color=c, ls=ls, marker=mk, ms=3.5, lw=1.1)
# labels at the line ends, spread apart vertically and joined to their points by thin leader lines
def _place(ys, gap=0.042):
    order = sorted(range(len(ys)), key=lambda i: ys[i]); out = list(ys)
    for a_, b_ in zip(order, order[1:]):
        if out[b_] - out[a_] < gap:
            out[b_] = out[a_] + gap
    return out
_ms = _r42["models"]
_ytop = 0.0
for side, key, ha, dx in ((0, "err_diffuse", "right", -0.16), (1, "err_drift", "left", 0.16)):
    ys0 = [_r42[key][m] for m in _ms]
    ys = _place(ys0)
    _ytop = max(_ytop, max(ys))
    for m, y0, y in zip(_ms, ys0, ys):
        bx.plot([side, side + dx * 0.8], [y0, y], color=_lab[m][1], lw=0.4)
        bx.text(side + dx, y, _lab[m][0], color=_lab[m][1], fontsize=5.6, ha=ha, va="center")
bx.set_ylim(0.33, _ytop + 0.04)
bx.set_xlim(-1.05, 2.05)
bx.set_xticks([0, 1])
bx.set_xticklabels(["diffusion\nmember", "drift\nmember"])
bx.set_ylabel("top-1 error")
bx.set_title(r"(b) $v = 0.042$: equal Bayes risk", fontsize=7.5)
fig.tight_layout(w_pad=1.2)
fig.savefig(f"{BASE}/paper/figures/fig_rank.pdf")
print("fig_rank.pdf written")

# the facts the figures were drawn from: paper/verify_claims.py compares this hash with facts.json
import hashlib
json.dump({"facts_sha256": hashlib.sha256(open(f"{BASE}/paper/facts.json", "rb").read()).hexdigest(),
           "figures": ["fig_examples.pdf", "fig_pairs.pdf", "fig_rank.pdf"]},
          open(f"{BASE}/paper/figures/fig_sources.json", "w"), indent=1)
print("fig_sources.json written")

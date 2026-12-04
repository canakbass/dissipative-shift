"""Applies the rules of dec4/RULES.md to the downloaded results.
    python dec4/analyze.py [results directory]      (prints and writes dec4/summary.json)
Written before any result of these runs was seen; tested on synthetic results only."""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import kendalltau, norm

HERE = os.path.dirname(os.path.abspath(__file__))
V = [0.0025, 0.005, 0.01, 0.021, 0.042, 0.089]
V_LO, V_HI = 0.0025, 0.042
SEEN = {"resnet50.tv_in1k", "resnet50.tv2_in1k"}       # their weights are two of the paper's six models
N_BOOT = 10000


def load(base):
    meta = {m["model"]: m for m in json.load(open(os.path.join(HERE, "models.json")))}
    err, norms, bits = {}, {}, {}
    for f in sorted(glob.glob(os.path.join(base, "**", "*.jsonl"), recursive=True)):
        rows = [json.loads(l) for l in open(f) if l.strip()]
        m = rows[0]["model"]
        if m not in meta:
            continue
        err[m] = {r["cond"]: r["err"] for r in rows}
        norms[m] = rows[0]
        p = f[:-len(".jsonl")] + "_correct.npz"
        if os.path.exists(p):
            z = np.load(p)
            bits[m] = {k: np.unpackbits(z[k], count=rows[0]["n"]).astype(np.int8) for k in z.files if "fog8_drift" in k}
    dropped = sorted(m for m in err if err[m]["clean"] > 1 - meta[m]["top1"] / 100 + 0.05)
    for m in dropped:
        del err[m]
    return meta, err, norms, bits, dropped


def informative(e, s, v):
    return all(e["clean"] + 0.01 < e[f"{s}_{f}_v{v}"] < 0.95 for f in ("drift", "diffuse"))


def ranking(err, models, s):
    out = {}
    for v in V:
        ms = [m for m in models if informative(err[m], s, v)]
        out[v] = dict(n=len(ms), tau=float(kendalltau([err[m][f"{s}_drift_v{v}"] for m in ms],
                                                      [err[m][f"{s}_diffuse_v{v}"] for m in ms]).statistic) if len(ms) > 2 else None)
    return out


def rule_ranking(r):
    ok = [v for v in V if v <= V_HI and r[v]["n"] >= 30]
    if V_LO not in ok or len(ok) < 2:
        return None, "incomplete"
    lo, hi = r[V_LO]["tau"], r[max(ok)]["tau"]
    if lo >= 0.8 and hi <= 0.5:
        return max(ok), "generalizes"
    return max(ok), "partly" if lo - hi >= 0.2 else "does not generalize"


def group_effect(err, T, C, conds, rng):
    """Transformer minus convnet error at equal clean error (least squares), with a bootstrap over models."""
    ms = np.array(T + C)
    g = np.array([1.0] * len(T) + [0.0] * len(C))
    clean = np.array([err[m]["clean"] for m in ms])
    Y = np.array([[err[m][c] for c in conds] for m in ms])

    def fit(i):
        X = np.c_[np.ones(len(i)), g[i], clean[i]]
        return np.linalg.lstsq(X, Y[i], rcond=None)[0][1]
    est = fit(np.arange(len(ms)))
    boot = np.array([fit(np.r_[rng.integers(0, len(T), len(T)), len(T) + rng.integers(0, len(C), len(C))]) for _ in range(N_BOOT)])
    ci = lambda x: [float(q) for q in np.quantile(x, [0.025, 0.975])]
    return ({c: dict(effect=float(est[k]), ci=ci(boot[:, k])) for k, c in enumerate(conds)},
            dict(effect=float(est[0] - est[1]), ci=ci(boot[:, 0] - boot[:, 1])))


def rule_group(drift, diffuse, diff):
    if diffuse["effect"] <= -0.05 and diffuse["ci"][1] < 0 and drift["effect"] >= 0.05 and drift["ci"][0] > 0:
        return "reverses"
    return "depends on the corruption" if diff["effect"] >= 0.10 and diff["ci"][0] > 0 else "does not change"


def certified(err, bits, models):
    """Stored 8-bit drift images: each model's error minus the lowest error of any model on the same stored images
    mapped back by the known map, paired per image, Bonferroni over all model-witness pairs."""
    out = {}
    for v in V:
        raw, inv = f"fog8_drift_v{v}", f"fog8_drift_inv_v{v}"
        ms = [m for m in models if m in bits and informative(err[m], "fog8", v)]
        ws = [m for m in models if m in bits]
        z = norm.ppf(1 - 0.05 / max(len(models) ** 2 * len(V), 1))
        best = []
        for m in ms:
            d = np.stack([bits[w][inv].astype(float) - bits[m][raw] for w in ws])     # 1 where only the witness is right
            best.append(float((d.mean(1) - z * d.std(1, ddof=1) / np.sqrt(d.shape[1])).max()))
        out[v] = dict(n=len(ms), positive=sum(b > 0 for b in best), median=float(np.median(best)) if best else None,
                      smallest=min(best) if best else None)
    return out


def main(base):
    meta, err, norms, bits, dropped = load(base)
    rng = np.random.default_rng(0)
    new = [m for m in err if m not in SEEN]
    T = [m for m in new if meta[m]["group"] == "transformer"]
    C = [m for m in new if meta[m]["group"] == "convnet" and norms[m]["bn"] and not norms[m]["ln"] and not norms[m]["gn"]]
    R = [m for m in err if meta[m]["group"] == "resnet50"]
    S = dict(n_models=len(err), n_missing=len(meta) - len(err) - len(dropped), dropped=dropped, n_transformer=len(T), n_convnet=len(C))
    for s in ("fogf", "fog8"):
        r = ranking(err, new, s)
        v, verdict = rule_ranking(r)
        e, d = group_effect(err, T, C, [f"{s}_drift_v{V_HI}", f"{s}_diffuse_v{V_HI}"], rng)
        S[s] = dict(ranking=r, ranking_v=v, ranking_outcome=verdict, group=e, group_difference=d,
                    group_outcome=rule_group(e[f"{s}_drift_v{V_HI}"], e[f"{s}_diffuse_v{V_HI}"], d),
                    ranking_resnet50_recipes=ranking(err, R, s),
                    gap_positive=sum(err[m][f"{s}_drift_v{v}"] > err[m][f"{s}_diffuse_v{v}"] for m in new for v in V if informative(err[m], s, v)),
                    gap_pairs=sum(informative(err[m], s, v) for m in new for v in V))
    S["realistic_outcome"] = ("same outcomes" if all(S["fogf"][k] == S["fog8"][k] for k in ("ranking_outcome", "group_outcome"))
                              else "outcomes differ")
    S["certified"] = certified(err, bits, new)
    S["contrast"] = {}
    for k in range(1, 6):
        raw, inv = f"contrast_s{k}", f"contrast_inv_s{k}"
        share = [(err[m][raw] - err[m][inv]) / (err[m][raw] - err[m]["clean"]) for m in err if err[m][raw] - err[m]["clean"] >= 0.05]
        e, _ = group_effect(err, T, C, [raw, inv], rng)
        S["contrast"][k] = dict(n=len(share), median_share_removed=float(np.median(share)) if share else None, group=e,
                                tau_raw_restored=float(kendalltau([err[m][raw] for m in err], [err[m][inv] for m in err]).statistic))
    sh = S["contrast"][5]["median_share_removed"]
    S["contrast_outcome"] = "mostly reversible" if sh is not None and sh >= 0.5 else "not mostly reversible"
    out = os.path.join(HERE if base == HERE else base, "summary.json")
    json.dump(S, open(out, "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE)

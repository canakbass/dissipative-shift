"""Applies the rules of oct27/PLAN.md (rules/2026-10-27_blur_full_budget.md) to the downloaded results.
    python oct27/summarize.py      (prints and writes oct27/summary.json)
Written before any result of these runs was seen.
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DET, HEAT = "gauss_blur", "blurfft_s15_a01"
SEEDS = [1, 2, 3]


def mean(xs):
    return sum(xs) / len(xs)


def rows(pattern, base=HERE):
    out = []
    for f in sorted(glob.glob(os.path.join(base, pattern))):
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out


def rule(ratios, ratio_of_means):
    if len(ratios) < 3:
        return "incomplete"
    if all(r > 1 for r in ratios):
        return "replicates" if ratio_of_means >= 2 else "weakens"
    return "does not replicate"


def summarize(frozen_rows, oracle_rows):
    R = {(r["family"], r["t"], r["seed"]): r for r in frozen_rows}
    O = {(r["family"], r["seed"]): r["err_oracle"] for r in oracle_rows if r.get("err_oracle") is not None and r["t"] == 2.0}
    seeds = [s for s in SEEDS if (DET, 2.0, s) in R and (HEAT, 2.0, s) in R]
    rem = {f: [R[(f, 2.0, s)]["err_frozen"] - R[(f, 2.0, s)]["err_bnadapt"] for s in seeds] for f in (DET, HEAT)}
    ratios = [d / h if h > 0 else float("inf") for d, h in zip(rem[DET], rem[HEAT])]
    rom = mean(rem[DET]) / mean(rem[HEAT]) if seeds else float("nan")
    out = dict(seeds=seeds, removed_det=rem[DET], removed_heat=rem[HEAT], ratio_per_seed=ratios,
               ratio_of_means=rom, outcome=rule(ratios, rom),
               frozen_det=mean([R[(DET, 2.0, s)]["err_frozen"] for s in seeds]) if seeds else None,
               frozen_heat=mean([R[(HEAT, 2.0, s)]["err_frozen"] for s in seeds]) if seeds else None)
    clean = [r["err_frozen"] for r in frozen_rows if r["family"] == "clean"]
    out["clean"] = mean(clean) if clean else None
    if all((f, s) in O for f in (DET, HEAT) for s in seeds) and seeds:
        orc = {f: mean([O[(f, s)] for s in seeds]) for f in (DET, HEAT)}
        gap = {f: out["frozen_det" if f == DET else "frozen_heat"] - orc[f] for f in (DET, HEAT)}
        bn = {f: mean([R[(f, 2.0, s)]["err_bnadapt"] for s in seeds]) for f in (DET, HEAT)}
        rec = {f: 1 - (bn[f] - orc[f]) / gap[f] for f in (DET, HEAT)}
        out.update(oracle_det=orc[DET], oracle_heat=orc[HEAT], gap_det=gap[DET], gap_heat=gap[HEAT],
                   gap_ratio=gap[DET] / gap[HEAT], recovered_det=rec[DET], recovered_heat=rec[HEAT],
                   recovered_ratio=rec[DET] / rec[HEAT])
    return out


def main():
    full = summarize(rows("blur-full-s*/output/*.jsonl"),
                     rows("blur-oracle-det-s*/output/*.jsonl") + rows("blur-oracle-heat-s*/output/*.jsonl"))
    ps15_rows = rows("blur-ps15-s*/output/*.jsonl")
    ps15 = summarize(ps15_rows, ps15_rows)
    ref_rows = rows("oct21/blur-joint-s*/output/*.jsonl", base=ROOT)
    ref = summarize(ref_rows, ref_rows)
    out = dict(budget_200=full, augmentation_ps15=ps15, reference_blur_joint_15=ref)
    json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
    for k, v in out.items():
        print(f"\n=== {k} ===")
        for kk, vv in v.items():
            print(f"  {kk}: {vv}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""LLM-judge analysis in one file: Table 10 known-issue check + per-item significance/CIs.

Subcommands (run from the repository root):

  check         Every dataset x strategy x model mean with any known data issue flagged, plus the source
                of each Table 10 value and the best value once flagged groups are dropped.
                -> results/judge_group_status.csv, results/judge_table10_check.csv
  significance  R2.3: bootstrap CIs on per-item usefulness and Kruskal model/strategy effects per dataset.
                -> results/judge_CIs.csv, results/judge_effects.csv

Both read the shipped per-item judge rows (data/judge/judge_scores_combined_100_23k.csv).
Examples:
  python src/evaluation/judge.py check
  python src/evaluation/judge.py significance

Was: judge_check.py + judge_significance.py.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
JUDGE_SCORES = ROOT / "data" / "judge" / "judge_scores_combined_100_23k.csv"
D = ["grammaticality", "relevance", "complexity", "answerability", "faithfulness", "usefulness"]
PAPER = {"EduProbe": [5.00, 4.99, 2.83, 5.00, 5.00, 4.33], "KhanQ": [5.00, 4.93, 2.52, 4.96, 5.00, 4.08],
         "SQuAD": [4.98, 4.73, 1.43, 4.48, 4.84, 3.77]}
CAP = ["gpt4o", "gemini", "llama"]
RNG = np.random.default_rng(20261122)


# ==============================================================================================
# check  (was judge_check.py)
# ==============================================================================================
def issue(strategy, model):
    s, local = strategy.lower(), model in ("flan_t5", "t5_finetuned")
    if strategy == "KHANQ_proposed":
        return "wrong passage in most prompts (B16)"
    if strategy.startswith("ICL_SquadDev"):
        return "same-passage examples (B12)"
    if strategy == "Squaddev_proposed":
        return "only 153 passages (B14)"
    if local and "icl" in s:
        return "input truncated, checked for FLAN-T5 (B11)"
    if local and ("hybri" in s or "rag" in s):
        return "long prompt, truncation untested (B11)"
    return ""


def check():
    rows = pd.read_csv(JUDGE_SCORES)
    groups = rows.groupby(["dataset", "strategy", "model"])[D].mean()
    groups.insert(0, "rows", rows.groupby(["dataset", "strategy", "model"]).size())
    groups = groups.reset_index()
    groups["known_issue"] = [issue(s, m) for s, m in zip(groups.strategy, groups.model)]
    groups.round(3).to_csv(ROOT / "results" / "judge_group_status.csv", index=False)

    table = []
    for dataset, values in PAPER.items():
        every = groups[groups.dataset == dataset]
        usable = every[every.known_issue == ""]
        for dimension, paper in zip(D, values):
            top, clean = every.loc[every[dimension].idxmax()], usable.loc[usable[dimension].idxmax()]
            table.append({"dataset": dataset, "dimension": dimension, "paper_value": paper,
                          "computed_value": round(top[dimension], 2), "source_model": top.model,
                          "source_strategy": top.strategy, "source_issue": top.known_issue,
                          "best_without_flagged": round(clean[dimension], 2), "clean_model": clean.model,
                          "clean_strategy": clean.strategy})
    table = pd.DataFrame(table)
    table.to_csv(ROOT / "results" / "judge_table10_check.csv", index=False)
    print(table[table.source_issue != ""].to_string(index=False))

    # Spread of mean usefulness across strategies and across models, API models, unflagged groups only.
    rows = rows.merge(groups[["dataset", "strategy", "model", "known_issue"]])
    api = rows[(rows.known_issue == "") & rows.model.isin(["gpt4o", "gemini", "llama"])]
    print("\nUsefulness by strategy family (API models, unflagged groups)")
    family = api.strategy.str.lower().map(
        lambda s: "simple" if "simple" in s else "hybrid" if "hybri" in s else "rag" if "rag" in s
        else "icl" if "icl" in s else "proposed")
    by = api.assign(family=family).groupby(["dataset", "family"]).usefulness.mean().unstack().round(2)
    print(by.to_string())
    print("\nSpread (max - min) of mean usefulness")
    for dataset, g in api.assign(family=family).groupby("dataset"):
        f, m = g.groupby("family").usefulness.mean(), g.groupby("model").usefulness.mean()
        print(f"  {dataset:9s} strategies {f.max() - f.min():.2f} ({len(f)} families) | models {m.max() - m.min():.2f}")


# ==============================================================================================
# significance  (was judge_significance.py)
# ==============================================================================================
def _bootci(x, n=5000):
    x = np.asarray(x, float)
    if len(x) < 3:
        return (np.nan, np.nan, np.nan)
    m = RNG.choice(x, size=(n, len(x)), replace=True).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def significance(path, outdir):
    warnings.filterwarnings("ignore")
    df = pd.read_csv(path)
    ci_rows, eff_rows = [], []
    for dset in sorted(df.dataset.unique()):
        d = df[df.dataset == dset]
        for mdl in sorted(d.model.unique()):
            x = d[d.model == mdl]['usefulness']
            if len(x) >= 3:
                m, lo, hi = _bootci(x.values)
                ci_rows.append(dict(dataset=dset, model=mdl, dim='usefulness',
                                    n=len(x), mean=round(m, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3)))
        # model effect (capable) on usefulness
        groups = [d[d.model == m]['usefulness'].values for m in CAP if (d.model == m).any()]
        if len(groups) >= 2:
            H, p = stats.kruskal(*groups)
            means = {m: d[d.model == m]['usefulness'].mean() for m in CAP if (d.model == m).any()}
            eff_rows.append(dict(dataset=dset, effect='model(capable)', test='Kruskal',
                                 stat=round(H, 1), p=f"{p:.2e}",
                                 spread=round(max(means.values()) - min(means.values()), 3)))
        # strategy effect (gpt4o) on usefulness
        g = d[d.model == 'gpt4o']
        sgroups = [g[g.strategy == s]['usefulness'].values for s in g.strategy.unique() if (g.strategy == s).sum() > 2]
        if len(sgroups) >= 2:
            H, p = stats.kruskal(*sgroups)
            sm = g.groupby('strategy')['usefulness'].mean()
            eff_rows.append(dict(dataset=dset, effect='strategy(gpt4o)', test='Kruskal',
                                 stat=round(H, 1), p=f"{p:.2e}", spread=round(sm.max() - sm.min(), 3)))
    outdir = Path(outdir)
    pd.DataFrame(ci_rows).to_csv(outdir / "judge_CIs.csv", index=False)
    pd.DataFrame(eff_rows).to_csv(outdir / "judge_effects.csv", index=False)
    print("=== Per-dataset usefulness: model vs strategy effect spreads (1-5 scale) ===")
    print(pd.DataFrame(eff_rows).to_string(index=False))
    print(f"\nWrote {outdir / 'judge_CIs.csv'}, {outdir / 'judge_effects.csv'}")


def main():
    ap = argparse.ArgumentParser(description="LLM-judge analysis (check / significance).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="Table 10 known-issue check (reproducible)")
    s = sub.add_parser("significance", help="R2.3 bootstrap CIs + Kruskal effects on usefulness")
    s.add_argument("--input", default=str(JUDGE_SCORES), help="per-item judge rows CSV")
    s.add_argument("--outdir", default=str(ROOT / "results"), help="where to write judge_CIs.csv / judge_effects.csv")
    a = ap.parse_args()
    if a.cmd == "check":
        check()
    elif a.cmd == "significance":
        significance(a.input, a.outdir)


if __name__ == "__main__":
    main()

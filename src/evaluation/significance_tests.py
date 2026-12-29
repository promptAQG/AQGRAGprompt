#!/usr/bin/env python3
"""
significance_tests.py — R2.3: bootstrap 95% CIs + paired significance tests.

Uses the PER-ITEM metric columns already in the evaluation workbooks
(<model>_output_q<N>__<METRIC>). Per row, each model's metric is the mean over
its q-slots; models are compared paired on the same rows.

Tests:
  * Bootstrap 95% CI of each (dataset, strategy, model, metric) mean (10k resamples).
  * Paired Wilcoxon signed-rank p-value + Cohen's dz for each model pair within a
    strategy (same rows) — this is the valid, like-for-like comparison.

Excluded per standing constraints: KhanQ 'KHANQ_proposed' sheet (join bug),
t5_finetuned (memorization). flan_t5 reported separately, not in headline pairs.

Run:  python significance_tests.py        # writes significance_results.csv + prints summary
Requires: pandas numpy scipy openpyxl
"""
import re, warnings, itertools
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")

RNG = np.random.default_rng(20261122)
FILES = {
    "KhanQ":         ("KhanQ_Generation_Evaluation_v2.xlsx", {"KHANQ_proposed"}),
    "EduProbe_long": ("EduProbe_LongPrompt_GenerationEvaluation_v2.xlsx", set()),
    "EduProbe_short":("EduProbe_ShortPrompt_Generation_Evaluation_v2.xlsx", set()),
    "EduProbe_wop":  ("EduProbe_wop_GenerationEvaluation_v2.xlsx", set()),
}
HEADLINE = ["gpt4o", "gemini", "llama"]      # paired tests among these
ALSO     = ["flan_t5"]                        # reported, not in headline pairs
METRICS  = ["BLEU4", "ROUGEL", "METEOR", "ChrF", "BERTScore"]

def per_row_model_metric(df, model, metric):
    """Mean over q-slots per row for one model+metric; returns a float Series (NaN if none)."""
    cols = [c for c in df.columns
            if re.fullmatch(rf"{re.escape(model)}_output_q\d+__{re.escape(metric)}", str(c))]
    if not cols:
        return None
    return df[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1, skipna=True)

def boot_ci(x, n=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 3: return (np.nan, np.nan, np.nan, len(x))
    means = RNG.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return (x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), len(x))

def cohens_dz(a, b):
    d = a - b; d = d[~np.isnan(d)]
    sd = d.std(ddof=1)
    return (d.mean() / sd) if sd > 0 else np.nan

rows_ci, rows_pair = [], []
for dset, (f, skip) in FILES.items():
    xl = pd.ExcelFile(f)
    for sheet in xl.sheet_names:
        if sheet in skip or sheet == "evaluation_summary":
            continue
        df = xl.parse(sheet)
        for metric in METRICS:
            series = {}
            for m in HEADLINE + ALSO:
                s = per_row_model_metric(df, m, metric)
                if s is not None and s.notna().sum() >= 3:
                    series[m] = s
            # bootstrap CIs
            for m, s in series.items():
                mean, lo, hi, n = boot_ci(s.values)
                rows_ci.append(dict(dataset=dset, strategy=sheet, model=m, metric=metric,
                                    mean=round(mean,4), ci_lo=round(lo,4), ci_hi=round(hi,4), n=n))
            # paired model-vs-model (headline only), aligned on rows present in both
            for a, b in itertools.combinations([m for m in HEADLINE if m in series], 2):
                sa, sb = series[a].align(series[b], join="inner")
                mask = sa.notna() & sb.notna()
                x, y = sa[mask].values, sb[mask].values
                if len(x) < 5: continue
                try:
                    p = stats.wilcoxon(x, y, zero_method="wilcox").pvalue
                except Exception:
                    p = np.nan
                rows_pair.append(dict(dataset=dset, strategy=sheet, metric=metric,
                                      pair=f"{a}-vs-{b}", n=len(x),
                                      mean_diff=round(float(np.mean(x-y)),4),
                                      cohens_dz=round(float(cohens_dz(x,y)),3),
                                      wilcoxon_p=None if np.isnan(p) else float(f"{p:.3e}"),
                                      sig_05=bool(p < 0.05) if not np.isnan(p) else None))

ci = pd.DataFrame(rows_ci); pair = pd.DataFrame(rows_pair)
ci.to_csv("significance_CIs.csv", index=False)
pair.to_csv("significance_pairs.csv", index=False)

# ---- focused summary: how often model differences are significant (BLEU4, BERTScore) ----
print("=== Paired model differences — share significant at p<0.05 ===")
for metric in ["BLEU4", "BERTScore"]:
    sub = pair[pair.metric == metric]
    if len(sub):
        sig = sub.sig_05.sum(); tot = sub.sig_05.notna().sum()
        print(f"  {metric:9s}: {sig}/{tot} model-pair comparisons significant")
print("\n=== Example CIs (KhanQ, BLEU4) ===")
print(ci[(ci.dataset=='KhanQ') & (ci.metric=='BLEU4')]
      [['strategy','model','mean','ci_lo','ci_hi','n']].to_string(index=False))
print("\nWrote significance_CIs.csv, significance_pairs.csv")

#!/usr/bin/env python3
"""Bloom-level analysis in one file: judged complexity by level, expert/LLM confusion, two-rater agreement.

Subcommands (run from the repository root):

  by-level         Judged rubric scores by INTENDED Bloom level, textbook corpus (R2.8). Model-based
                   check (the judge was not told the level). Reads the shipped judge data; reproducible.
                   -> results/bloom_by_level.csv, bloom_complexity_distribution.csv, bloom_tests.csv
  confusion        Intended-vs-expert (and optionally vs LLM) Bloom-level confusion matrix (R2.8 / B27).
                   Needs the completed expert rating sheet (--ratings; not shipped).
                   -> results/bloom_expert_confusion.csv [, _llm.csv, bloom_expert_vs_llm_confusion_all.csv]
  rater-agreement  Two-rater inter-rater agreement + validity + LLM validation (R2.4 / R2.8). Needs both
                   raters' sheets (rater 2 not shipped). -> results/bloom_*_confusion.csv + metric CSVs

Examples:
  python src/evaluation/bloom.py by-level
  python src/evaluation/bloom.py confusion --ratings path/to/bloom_expert_rating_sheet.xlsx [--llm results/bloom_llm_predictions.csv]
  python src/evaluation/bloom.py rater-agreement

Was: bloom_check.py + bloom_expert_confusion.py + bloom_two_rater_analysis.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
LEVELS = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
IDX = {l: i for i, l in enumerate(LEVELS)}
HIGHER = {"Analyze", "Evaluate", "Create"}


# ==============================================================================================
# by-level  (was bloom_check.py) -- reproducible from the shipped judge data
# ==============================================================================================
_D = ["grammaticality", "relevance", "complexity", "answerability", "faithfulness", "usefulness"]
_UNAFFECTED = ["proposed", "ICL3", "ICL5", "ICL7"]       # prompts without the retrieval/Hybrid problems


def _holm(p):
    order = p.sort_values()
    return (order * range(len(order), 0, -1)).cummax().clip(upper=1).reindex(p.index)


def by_level():
    data = pd.read_csv(ROOT / "data" / "judge" / "judge_question_matched_full.csv")
    data = data[data.model.isin(["gemini", "gpt4o", "llama"]) & data.bloom_level.isin(LEVELS)]
    data["level"] = pd.Categorical(data.bloom_level, LEVELS, ordered=True)
    subsets = {"all level-based strategies": data, "Proposed and ICL only": data[data.strategy.isin(_UNAFFECTED)]}

    tables, dists, tests = [], [], []
    for name, d in subsets.items():
        for model, g in [("all three", d)] + list(d.groupby("model")):
            mean = g.groupby("level", observed=False)[_D].mean()
            mean.insert(0, "questions", g.groupby("level", observed=False).size())
            tables.append(mean.reset_index().assign(subset=name, model=model))
            share = pd.crosstab(g.level, g.complexity, normalize="index").mul(100)
            share = share.reindex(columns=[1, 2, 3, 4, 5], fill_value=0)
            share.columns = [f"pct_scored_{c}" for c in share.columns]
            dists.append(share.reset_index().assign(subset=name, model=model))
        # The passage is the unit: average over models and strategies within each passage and level.
        for dimension in ["complexity", "answerability", "faithfulness"]:
            wide = d.groupby(["passage_index", "level"], observed=True)[dimension].mean().unstack()[LEVELS]
            overall = friedmanchisquare(*[wide[c] for c in LEVELS])
            rho = spearmanr(list(range(1, 7)) * len(wide), wide.to_numpy().ravel()).statistic
            tests.append({"subset": name, "dimension": dimension, "comparison": "six levels (Friedman)",
                          "passages": len(wide), "difference": None, "p_value": overall.pvalue,
                          "spearman_rho_level_vs_score": rho})
            pairs = list(zip(LEVELS, LEVELS[1:])) + [("Remember", "Create")]
            for low, high in pairs:
                diff = wide[high] - wide[low]
                tests.append({"subset": name, "dimension": dimension, "comparison": f"{high} minus {low}",
                              "passages": len(wide), "difference": diff.mean(),
                              "p_value": wilcoxon(diff).pvalue if (diff != 0).any() else 1.0})

    table = pd.concat(tables)[["subset", "model", "level", "questions"] + _D]
    dist = pd.concat(dists)
    tests = pd.DataFrame(tests)
    pairwise = tests.comparison.str.contains("minus")
    for _, g in tests[pairwise].groupby(["subset", "dimension"]):
        tests.loc[g.index, "p_holm"] = _holm(g.p_value)
    out = ROOT / "results"
    table.round(3).to_csv(out / "bloom_by_level.csv", index=False)
    dist.round(1).to_csv(out / "bloom_complexity_distribution.csv", index=False)
    tests.round(6).to_csv(out / "bloom_tests.csv", index=False)

    pd.set_option("display.width", 200)
    for name in subsets:
        t = table[table.subset == name]
        print(f"\n=== {name}: mean scores by intended level (three models)")
        print(t[t.model == "all three"].set_index("level")[["questions"] + _D].round(2).to_string())
        print("complexity by model")
        print(t[t.model != "all three"].pivot(index="level", columns="model", values="complexity")
              .reindex(LEVELS).round(2).to_string())
        print("share of questions at each complexity score (%)")
        s = dist[(dist.subset == name) & (dist.model == "all three")].set_index("level")
        print(s.drop(columns=["subset", "model"]).round(1).to_string())
        print(tests[tests.subset == name].drop(columns="subset").round(4).to_string(index=False))


# ==============================================================================================
# confusion  (was bloom_expert_confusion.py) -- needs the expert rating sheet
# ==============================================================================================
def _qwk6(a, b, n=6):
    O = np.zeros((n, n))
    for x, y in zip(a, b):
        O[x, y] += 1
    if O.sum() == 0:
        return np.nan
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = np.array([[(i - j) ** 2 for j in range(n)] for i in range(n)]) / (n - 1) ** 2
    return 1 - (W * O).sum() / (W * E).sum() if (W * E).sum() else np.nan


def _confusion_stats(row, col, row_name, col_name):
    a = [IDX[x] for x in row]
    b = [IDX[x] for x in col]
    exact = np.mean(np.array(a) == np.array(b))
    within1 = np.mean(np.abs(np.array(a) - np.array(b)) <= 1)
    print(f"{row_name} vs {col_name}: n={len(a)}  exact={exact:.3f}  within-one-level={within1:.3f}  weighted-kappa={_qwk6(a, b):.3f}")
    cm = pd.crosstab(pd.Series(list(row), name=row_name),
                     pd.Series(list(col), name=col_name)).reindex(index=LEVELS, columns=LEVELS, fill_value=0)
    return cm


def confusion_cmd(a):
    key = pd.read_csv(a.key, dtype=str)
    rt = pd.read_excel(a.ratings, sheet_name="rate", dtype=str)
    rt = rt[["rating_id", "expert_bloom_level"]].dropna(subset=["expert_bloom_level"])
    rt["expert_bloom_level"] = rt.expert_bloom_level.str.strip().str.title()
    # dall = every item with a valid expert rating (up to all 115, including not_specified).
    dall = key.merge(rt, on="rating_id", how="inner")
    dall = dall[dall.expert_bloom_level.isin(LEVELS)]
    # d = items that ALSO have a defined intended level (the 91). The intended-vs matrices
    # need an intended label, so 'not_specified' items (simple/RAG/local) are excluded there.
    d = dall[dall.intended_bloom_level.isin(LEVELS)]
    print(f"{len(dall)} items rated; {len(d)} of {len(key)} also have an intended level (used for the intended-vs matrices)")

    cm = _confusion_stats(d.intended_bloom_level, d.expert_bloom_level, "intended", "expert")
    cm.to_csv(ROOT / "results" / "bloom_expert_confusion.csv")
    print("\nintended (rows) vs expert (cols):\n", cm.to_string())

    if a.llm:
        llm = pd.read_csv(a.llm, dtype=str)[["rating_id", "llm_bloom_level"]]
        llm = llm[llm.llm_bloom_level.isin(LEVELS)]
        # intended vs LLM — 91 (needs intended level)
        d2 = d.merge(llm, on="rating_id", how="inner")
        print()
        cm2 = _confusion_stats(d2.intended_bloom_level, d2.llm_bloom_level, "intended", "llm")
        cm2.to_csv(ROOT / "results" / "bloom_expert_confusion_llm.csv")
        # expert vs LLM — ALL items both labelled (up to 115; no intended level needed)
        dall2 = dall.merge(llm, on="rating_id", how="inner")
        print()
        cm3 = _confusion_stats(dall2.expert_bloom_level, dall2.llm_bloom_level, "expert", "llm")
        cm3.to_csv(ROOT / "results" / "bloom_expert_vs_llm_confusion_all.csv")
        print("\nexpert (rows) vs LLM (cols), ALL rated items:\n", cm3.to_string())


# ==============================================================================================
# rater-agreement  (was bloom_two_rater_analysis.py) -- needs both raters' sheets
# ==============================================================================================
def to_idx(s):
    return pd.Series(s).map(IDX)


def confusion(a, b):
    """rows=a, cols=b, over the 6 levels (ints 0..5)."""
    M = np.zeros((6, 6), float)
    for x, y in zip(a, b):
        M[int(x), int(y)] += 1
    return M


def agree_stats(a, b):
    """a,b are aligned int-coded label arrays (0..5). Returns dict of metrics."""
    a = np.asarray(a, int); b = np.asarray(b, int)
    n = len(a)
    if n == 0:
        return dict(n=0, exact=np.nan, within1=np.nan, qwk=np.nan, cohen=np.nan)
    exact = np.mean(a == b)
    within1 = np.mean(np.abs(a - b) <= 1)
    O = confusion(a, b)
    W = np.array([[(i - j) ** 2 for j in range(6)] for i in range(6)]) / 25.0
    E = np.outer(O.sum(1), O.sum(0)) / n
    denom = (W * E).sum()
    qwk = 1 - (W * O).sum() / denom if denom > 0 else np.nan
    po = exact
    pe = (O.sum(1) * O.sum(0)).sum() / n ** 2
    cohen = (po - pe) / (1 - pe) if (1 - pe) > 0 else np.nan
    return dict(n=n, exact=exact, within1=within1, qwk=qwk, cohen=cohen)


def boot_ci(a, b, fn, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, int); b = np.asarray(b, int); n = len(a)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        vals.append(fn(a[idx], b[idx]))
    vals = np.array([v for v in vals if not np.isnan(v)])
    return (np.nan, np.nan) if len(vals) == 0 else (np.percentile(vals, 2.5), np.percentile(vals, 97.5))


def per_level_recall(ref, pred):
    """For each reference level: fraction where pred == ref (exact) and within-one."""
    ref = np.asarray(ref, int); pred = np.asarray(pred, int)
    rows = []
    for i, l in enumerate(LEVELS):
        m = ref == i
        nn = m.sum()
        rows.append(dict(level=l, n=int(nn),
                         exact=np.mean(pred[m] == i) if nn else np.nan,
                         within1=np.mean(np.abs(pred[m] - i) <= 1) if nn else np.nan))
    return pd.DataFrame(rows)


def higher_order_recall(intended, other):
    """Of intended higher-order items, fraction the other rater also put in {Analyze,Evaluate,Create}."""
    intended = np.asarray(intended, int); other = np.asarray(other, int)
    hi = {IDX[x] for x in HIGHER}
    m = np.isin(intended, list(hi))
    return np.mean(np.isin(other[m], list(hi))) if m.sum() else np.nan


def fmt(d):
    return (f"n={d['n']:>3} exact={d['exact']:.3f} within1={d['within1']:.3f} "
            f"QWK={d['qwk']:.3f} Cohen={d['cohen']:.3f}")


def rater_agreement(a):
    r1 = pd.read_excel(a.rater1, sheet_name="rate")
    r2 = pd.read_excel(a.rater2, sheet_name="rate")
    key = pd.read_csv(a.key)
    llm = pd.read_csv(a.llm)

    # ---------- Step 1: merge + sanity ----------
    df = r1[["rating_id", "expert_bloom_level", "expert_confidence_1to5",
             "answerable_from_passage_YN"]].rename(columns={
        "expert_bloom_level": "r1", "expert_confidence_1to5": "conf1",
        "answerable_from_passage_YN": "ans1"})
    df = df.merge(r2[["rating_id", "expert_bloom_level", "expert_confidence_1to5",
                      "answerable_from_passage_YN"]].rename(columns={
        "expert_bloom_level": "r2", "expert_confidence_1to5": "conf2",
        "answerable_from_passage_YN": "ans2"}), on="rating_id")
    df = df.merge(key[["rating_id", "intended_bloom_level", "model", "strategy"]]
                  .rename(columns={"intended_bloom_level": "intended"}), on="rating_id")
    df = df.merge(llm[["rating_id", "llm_bloom_level"]].rename(
        columns={"llm_bloom_level": "llm"}), on="rating_id")

    bad = {c: sorted(set(df[c].dropna()) - set(LEVELS)) for c in ["r1", "r2", "llm"]}
    bad = {c: v for c, v in bad.items() if v}
    n_total = len(df)
    has_int = df["intended"].isin(LEVELS)
    print("=" * 72)
    print(f"STEP 1  rows={n_total}  with intended level={has_int.sum()}  "
          f"not_specified={(~has_int).sum()}  invalid labels={bad or 'none'}")

    for c in ["r1", "r2", "llm", "intended"]:
        df[c + "_i"] = to_idx(df[c])

    # ---------- Step 2: inter-rater R1 vs R2 (n=115) ----------
    s = agree_stats(df.r1_i, df.r2_i)
    ci_qwk = boot_ci(df.r1_i.values, df.r2_i.values, lambda x, y: agree_stats(x, y)["qwk"])
    ci_ex = boot_ci(df.r1_i.values, df.r2_i.values, lambda x, y: agree_stats(x, y)["exact"])
    print("=" * 72)
    print("STEP 2  inter-rater R1 vs R2 :", fmt(s))
    print(f"        95% CI exact [{ci_ex[0]:.3f},{ci_ex[1]:.3f}]  QWK [{ci_qwk[0]:.3f},{ci_qwk[1]:.3f}]")
    pd.DataFrame(confusion(df.r1_i, df.r2_i), index=LEVELS, columns=LEVELS).to_csv(
        f"{a.outdir}/bloom_r1_vs_r2_confusion.csv")
    per_level_recall(df.r1_i, df.r2_i).to_csv(f"{a.outdir}/bloom_r1_vs_r2_perlevel.csv", index=False)

    # ---------- Step 3: human consensus ----------
    agree = (df.r1_i == df.r2_i)
    df["consensus"] = np.where(agree, df.r1, np.nan)        # strict consensus
    # resolved: agree -> that label; disagree -> higher of the two (ordinal, conservative)
    df["human_resolved_i"] = np.where(agree, df.r1_i, np.maximum(df.r1_i, df.r2_i))
    df["human_resolved"] = pd.Series(df.human_resolved_i).map({i: l for l, i in IDX.items()})
    print("=" * 72)
    print(f"STEP 3  consensus: agree={int(agree.sum())}/{n_total} "
          f"({agree.mean():.1%})  disagree={int((~agree).sum())}  "
          f"(resolved by higher-level rule for validity checks)")

    # ---------- Step 4: validity intended vs human (n with intended) ----------
    d4 = df[has_int].copy()
    print("=" * 72)
    print(f"STEP 4  validity intended vs human (n={len(d4)})")
    rows4 = []
    for name, col in [("intended_vs_R1", "r1_i"), ("intended_vs_R2", "r2_i"),
                      ("intended_vs_resolved", "human_resolved_i")]:
        st = agree_stats(d4.intended_i, d4[col])
        ho = higher_order_recall(d4.intended_i, d4[col])
        print(f"        {name:22} {fmt(st)}  higher-order recall={ho:.3f}")
        rows4.append(dict(comparison=name, **st, higher_order_recall=ho))
    pd.DataFrame(rows4).to_csv(f"{a.outdir}/bloom_validity_intended_vs_human.csv", index=False)
    pd.DataFrame(confusion(d4.intended_i, d4.r1_i), index=LEVELS, columns=LEVELS).to_csv(
        f"{a.outdir}/bloom_intended_vs_r1_confusion.csv")
    pd.DataFrame(confusion(d4.intended_i, d4.r2_i), index=LEVELS, columns=LEVELS).to_csv(
        f"{a.outdir}/bloom_intended_vs_r2_confusion.csv")

    # ---------- Step 5: LLM vs human and vs intended ----------
    print("=" * 72)
    print("STEP 5  LLM validation")
    rows5 = []
    for name, sub, col in [("llm_vs_R1", df, "r1_i"), ("llm_vs_R2", df, "r2_i"),
                           ("llm_vs_resolved", df, "human_resolved_i"),
                           ("llm_vs_intended", d4, "intended_i")]:
        st = agree_stats(sub.llm_i, sub[col])
        print(f"        {name:18} {fmt(st)}")
        rows5.append(dict(comparison=name, **st))
    pd.DataFrame(rows5).to_csv(f"{a.outdir}/bloom_llm_validation.csv", index=False)
    pd.DataFrame(confusion(d4.intended_i, d4.llm_i), index=LEVELS, columns=LEVELS).to_csv(
        f"{a.outdir}/bloom_intended_vs_llm_confusion.csv")
    # is LLM as good as a 2nd human? compare llm-vs-R1 to R2-vs-R1
    print(f"        reference: R1 vs R2 QWK={s['qwk']:.3f}  "
          f"(LLM is 'as good as a 2nd rater' if llm-vs-human QWK is close)")

    # ---------- Step 6: secondary signals ----------
    print("=" * 72)
    conf = pd.concat([df.conf1, df.conf2]).astype(float)
    ans_all = pd.concat([df.ans1, df.ans2]).astype(str).str.strip().str.lower()
    frac_yes = (ans_all == "yes").mean()
    frac_notno = (ans_all != "no").mean()
    # high-confidence subset: both raters >=4
    hc = (df.conf1 >= 4) & (df.conf2 >= 4)
    st_all = agree_stats(df.r1_i, df.r2_i)
    st_hc = agree_stats(df[hc].r1_i, df[hc].r2_i)
    print(f"STEP 6  mean confidence R1={df.conf1.mean():.2f} R2={df.conf2.mean():.2f} "
          f"(pooled {conf.mean():.2f})")
    print(f"        answerable: Yes={frac_yes:.1%}  not-No (Yes/Partly)={frac_notno:.1%}")
    print(f"        R1vsR2 all: exact={st_all['exact']:.3f} QWK={st_all['qwk']:.3f}  |  "
          f"high-conf(both>=4, n={int(hc.sum())}): exact={st_hc['exact']:.3f} QWK={st_hc['qwk']:.3f}")
    pd.DataFrame([
        dict(signal="mean_confidence_r1", value=df.conf1.mean()),
        dict(signal="mean_confidence_r2", value=df.conf2.mean()),
        dict(signal="answerable_yes_frac", value=frac_yes),
        dict(signal="answerable_not_no_frac", value=frac_notno),
        dict(signal="highconf_n", value=int(hc.sum())),
        dict(signal="highconf_exact", value=st_hc["exact"]),
        dict(signal="highconf_qwk", value=st_hc["qwk"]),
    ]).to_csv(f"{a.outdir}/bloom_secondary_signals.csv", index=False)

    df.to_csv(f"{a.outdir}/bloom_human_validation_merged.csv", index=False)
    print("=" * 72)
    print("wrote: bloom_human_validation_merged.csv + 8 metric/confusion CSVs to", a.outdir)


def main():
    ap = argparse.ArgumentParser(description="Bloom-level analysis (by-level / confusion / rater-agreement).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("by-level", help="judged rubric scores by intended Bloom level (reproducible)")
    c = sub.add_parser("confusion", help="intended-vs-expert/LLM confusion matrix (needs --ratings)")
    c.add_argument("--ratings", required=True, help="completed bloom_expert_rating_sheet.xlsx")
    c.add_argument("--key", default=str(ROOT / "data" / "bloom" / "bloom_expert_key.csv"))
    c.add_argument("--llm", default="", help="optional results/bloom_llm_predictions.csv")
    r = sub.add_parser("rater-agreement", help="two-rater inter-rater agreement + validity (needs both sheets)")
    r.add_argument("--rater1", default="data/bloom/bloom_expert_rating_sheet.xlsx")
    r.add_argument("--rater2", default="data/bloom/bloom_expert_rating_sheet (1).xlsx")
    r.add_argument("--key", default="data/bloom/bloom_expert_key.csv")
    r.add_argument("--llm", default="results/bloom_llm_predictions.csv")
    r.add_argument("--outdir", default="results")
    a = ap.parse_args()
    if a.cmd == "by-level":
        by_level()
    elif a.cmd == "confusion":
        confusion_cmd(a)
    elif a.cmd == "rater-agreement":
        rater_agreement(a)


if __name__ == "__main__":
    main()

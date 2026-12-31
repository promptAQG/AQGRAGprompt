#!/usr/bin/env python3
"""Bloom-level analysis of the textbook questions.

Run from the repository root:

    python src/evaluation/bloom.py by-level     # judge scores by the intended level
    python src/evaluation/bloom.py agreement    # intended, human and LLM-assigned levels
    python src/evaluation/bloom.py              # both

Reads:   data/Evaluation/textbook_LLM_as_a_judge.csv, human_evaluation.xlsx, bloom_llm_predictions.csv
Writes:  results/bloom_by_level.csv, bloom_level_tests.csv, bloom_agreement.csv, bloom_confusion.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon

from common import API_MODELS, DIMENSIONS, EVAL, LEVELS, agreement, holm, write
from human_validation_analysis import load_evaluators


def by_level():
    d = pd.read_csv(EVAL / "textbook_LLM_as_a_judge.csv")
    d = d[d.model.isin(API_MODELS) & d.bloom_level.isin(LEVELS)]
    table = d.groupby("bloom_level")[DIMENSIONS].mean().reindex(LEVELS).round(3)
    table.insert(0, "questions", d.groupby("bloom_level").size())
    write(table.reset_index(), "bloom_by_level.csv")
    print(table.to_string())
    rows = []
    for dim in DIMENSIONS:
        # The passage is the unit: average over models and strategies first.
        wide = d.groupby(["query_id", "bloom_level"])[dim].mean().unstack()[LEVELS]
        rho = spearmanr(np.tile(range(6), len(wide)), wide.to_numpy().ravel()).statistic
        rows.append({"dimension": dim, "comparison": "six levels (Friedman)", "queries": len(wide),
                     "spearman_level_vs_score": rho, "p": friedmanchisquare(*[wide[c] for c in LEVELS]).pvalue})
        pairs = list(zip(LEVELS, LEVELS[1:])) + [("Remember", "Create")]
        diffs = [wide[high] - wide[low] for low, high in pairs]
        p = [wilcoxon(x).pvalue if (x != 0).any() else 1.0 for x in diffs]
        rows += [{"dimension": dim, "comparison": f"{high} minus {low}", "queries": len(wide), "difference": x.mean(),
                  "p": q, "p_holm": h} for (low, high), x, q, h in zip(pairs, diffs, p, holm(p))]
    write(pd.DataFrame(rows).round(6), "bloom_level_tests.csv")


def level_agreement():
    a, b = (d.loc["textbook"] for d in load_evaluators())
    llm = pd.read_csv(EVAL / "bloom_llm_predictions.csv", dtype={"item_id": str}).set_index("item_id").llm_bloom_level
    code = {level: i for i, level in enumerate(LEVELS)}
    d = pd.DataFrame({"intended": a.intended_bloom_level, "evaluator_1": a.bloom_rating_human,
                      "evaluator_2": b.bloom_rating_human, "llm": llm}).map(code.get)
    d["consensus"] = d[["evaluator_1", "evaluator_2"]].max(axis=1)      # a disagreement goes to the higher level
    rng, rows = np.random.default_rng(0), []
    for x, y in (("evaluator_1", "evaluator_2"), ("intended", "evaluator_1"), ("intended", "evaluator_2"),
                 ("intended", "consensus"), ("intended", "llm"), ("llm", "evaluator_1"), ("llm", "evaluator_2"),
                 ("llm", "consensus")):
        g = d.dropna(subset=[x, y])
        row = {"a": x, "b": y, **agreement(g[x], g[y], 0, 5)}
        boot = [agreement(s[x], s[y], 0, 5)["weighted_kappa"]
                for s in (g.iloc[rng.integers(0, len(g), len(g))] for _ in range(1000))]
        row["kappa_ci_low"], row["kappa_ci_high"] = np.percentile(boot, [2.5, 97.5])
        if x == "intended":
            row["higher_order_kept"] = (g[g[x] >= 3][y] >= 3).mean()
        rows.append(row)
    out = pd.DataFrame(rows).round(3)
    write(out, "bloom_agreement.csv")
    print(out.to_string(index=False))
    g = d.dropna(subset=["intended"])
    confusion = pd.crosstab(g.intended, g.consensus).reindex(index=range(6), columns=range(6), fill_value=0)
    confusion.index, confusion.columns = pd.Index(LEVELS, name="intended"), LEVELS
    write(confusion.reset_index(), "bloom_confusion.csv")
    print(confusion.to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["by-level", "agreement"])
    command = ap.parse_args().command
    if command != "agreement":
        by_level()
    if command != "by-level":
        level_agreement()


if __name__ == "__main__":
    main()

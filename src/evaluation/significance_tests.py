#!/usr/bin/env python3
"""Paired significance tests on the reference-based scores of the three general-purpose models.

Run from the repository root:  python src/evaluation/significance_tests.py [--metric BERTScore]

For every dataset the unit is the record (EduProbe, KhanQ) or the passage (SQuAD). The Friedman test
compares the models within each strategy; paired Wilcoxon tests with Holm correction compare each pair
of models. Strategies are compared in the same way within each model on the units they share.

Reads:   data/Evaluation/{eduprobe,khanq,squad}_automated_metrics.csv.gz
Writes:  results/significance_tests.csv
"""
import argparse
import itertools

import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from automated_metrics import load, squad_unit_means
from common import API_MODELS, METRICS, holm, write


def units():
    """Rows with a `unit` that identifies the same item across models and strategies."""
    e = load("eduprobe")
    for name, g in e.groupby("variant"):
        yield f"EduProbe {name}", g.assign(unit=g.context_id)
    k = load("khanq")
    yield "KhanQ", k[~k.reference_in_prompt].assign(unit=lambda d: d.context_id)
    s = load("squad")
    s = squad_unit_means(s[~s.same_passage_example & ~s.encoding_mismatch & ~s.strategy.str.endswith("_filtered")])
    yield "SQuAD", s.assign(unit=s.passage_id)


def compare(wide, labels):
    wide = wide.dropna()
    if wide.shape[1] < 2 or len(wide) < 10:
        return []
    rows = []
    if wide.shape[1] > 2:
        test = friedmanchisquare(*[wide[c] for c in wide])
        rows.append({**labels, "test": "Friedman", "a": "all", "b": "", "n": len(wide), "p": test.pvalue})
    pairs = []
    for a, b in itertools.combinations(wide.columns, 2):
        diff = wide[a] - wide[b]
        pairs.append({**labels, "test": "Wilcoxon", "a": a, "b": b, "n": len(wide), "mean_a_minus_b": diff.mean(),
                      "p": wilcoxon(diff).pvalue if (diff != 0).any() else 1.0})
    for row, p in zip(pairs, holm([r["p"] for r in pairs])):
        row["p_holm"] = p
    return rows + pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", choices=METRICS, default="BERTScore")
    metric = ap.parse_args().metric
    rows = []
    for dataset, d in units():
        d = d[d.model.isin(API_MODELS)]
        cell = d.groupby(["strategy", "model", "unit"])[metric].mean()
        for strategy in d.strategy.unique():
            rows += compare(cell[strategy].unstack(0), {"dataset": dataset, "within": strategy, "compared": "models"})
        for model in API_MODELS:
            rows += compare(cell.xs(model, level="model").unstack(0),
                            {"dataset": dataset, "within": model, "compared": "strategies"})
    out = pd.DataFrame(rows).assign(metric=metric)
    write(out, "significance_tests.csv")
    pairs = out[out.test == "Wilcoxon"]
    print(pairs.assign(significant=pairs.p_holm < 0.05).groupby(["dataset", "compared"]).significant
          .agg(["sum", "size"]).rename(columns={"sum": "significant_after_Holm", "size": "pairs"}).to_string())


if __name__ == "__main__":
    main()

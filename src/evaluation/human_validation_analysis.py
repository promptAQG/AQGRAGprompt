#!/usr/bin/env python3
"""Agreement between the two human evaluators, and between them and the LLM judge.

Run from the repository root:  python src/evaluation/human_validation_analysis.py

Reads:   data/Evaluation/human_evaluation.xlsx, judge_scores_for_human_items.csv
Writes:  results/human_validation_agreement.csv
"""
import numpy as np
import pandas as pd

from common import DIMENSIONS, EVAL, agreement, write


def load_evaluators():
    sheets = pd.read_excel(EVAL / "human_evaluation.xlsx", sheet_name=["Evaluator 1", "Evaluator 2"],
                           dtype={"item_id": str})
    a, b = (s.set_index(["part", "item_id"]) for s in sheets.values())
    assert a.index.equals(b.index) and (a.generated_question == b.generated_question).all()
    return a, b


def main():
    a, b = load_evaluators()
    judge = pd.read_csv(EVAL / "judge_scores_for_human_items.csv", dtype={"item_id": str})
    judge = judge.set_index(["part", "item_id"]).reindex(a.index)
    rows = []
    for part in ("datasets", "textbook"):
        for dim in DIMENSIONS:
            x, y, j = (d.loc[part, dim] for d in (a, b, judge))
            has = j.notna()
            rounded = np.floor((x + y) / 2 + 0.5)
            for pair, p, q in (("evaluator 1 vs evaluator 2", x, y), ("evaluator 1 vs judge", x[has], j[has]),
                               ("evaluator 2 vs judge", y[has], j[has]),
                               ("rounded evaluator mean vs judge", rounded[has], j[has])):
                rows.append({"part": part, "pair": pair, "dimension": dim, **agreement(p, q, 1, 5)})
    out = pd.DataFrame(rows).drop(columns="cohen_kappa").round(3)
    write(out, "human_validation_agreement.csv")
    print(out.groupby(["part", "pair"])[["n", "exact", "within_one", "weighted_kappa"]].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()

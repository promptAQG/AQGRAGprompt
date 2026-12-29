#!/usr/bin/env python3
"""Agreement between the two evaluators' rating sheets, and between them and the LLM judge.

Run from the repository root:  python src/evaluation/human_validation_analysis.py
Reads Evaluation/human_evaluation.xlsx (sheets 'Evaluator 1' and 'Evaluator 2'); each sheet has a
'part' column (datasets/textbook) and the six 1-5 criteria plus the question text. Evaluators are
labelled A and B (no names are written). Writes results/human_validation_*.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CRIT = ["grammaticality", "relevance", "complexity", "answerability", "faithfulness", "usefulness"]
HUMAN_EVAL = ROOT / "data" / "Evaluation" / "human_evaluations_both_evaluators.xlsx"   # uploaded repo file (sheets 'Evaluator 1' / 'Evaluator 2')
SHEET = {"A": "Evaluator 1", "B": "Evaluator 2"}             # evaluator label -> workbook sheet


def qwk(a, b, lo=1, hi=5):
    a, b = np.asarray(a, int), np.asarray(b, int)
    n = hi - lo + 1
    O = np.zeros((n, n))
    for x, y in zip(a, b):
        O[x - lo, y - lo] += 1
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = np.array([[(i - j) ** 2 for j in range(n)] for i in range(n)]) / (n - 1) ** 2
    return 1 - (W * O).sum() / (W * E).sum() if (W * E).sum() else np.nan


def agree(x, y):
    d = np.abs(np.asarray(x) - np.asarray(y))
    return dict(n=len(d), exact=round((d == 0).mean(), 3), within1=round((d <= 1).mean(), 3),
                qwk=round(qwk(x, y), 3), spearman=round(pd.Series(x).corr(pd.Series(y), method="spearman"), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(HUMAN_EVAL),
                    help="human-evaluation workbook (sheets 'Evaluator 1' / 'Evaluator 2')")
    a = ap.parse_args()
    sets = {}
    for who, sheet in SHEET.items():
        df = pd.read_excel(a.file, sheet_name=sheet, dtype={"item_id": str})
        for part in ("datasets", "textbook"):
            sets[(who, part)] = df[df["part"] == part].set_index("item_id")
    rows, means = [], []
    # judge scores
    jd = pd.read_csv(ROOT / "data" / "judge" / "judge_results_all_clean.csv")
    jt = pd.read_csv(ROOT / "data" / "judge" / "judge_question_matched_full.csv", dtype={"item_id": str}).drop_duplicates("item_id").set_index("item_id")
    for part in ("datasets", "textbook"):
        A, B = sets[("A", part)], sets[("B", part)]
        assert list(A.index) == list(B.index), "sheets list different items"
        text = "generated_question"
        assert (A[text] == B[text]).all(), "question text differs between the sheets"
        for c in CRIT:
            rows.append(dict(part=part, pair="A vs B", criterion=c, **agree(A[c], B[c])))
        cons = (A[CRIT] + B[CRIT]) / 2
        if part == "textbook":
            J = jt.reindex(A.index)
        else:
            key = ["dataset", "model", "strategy", "passage_variant", "qa_index"]
            jd["_q"] = jd["question"].astype(str).str.strip()
            jj = jd.drop_duplicates(key + ["_q"])
            tmp = A.reset_index()[["item_id"] + key + [text]].assign(_q=lambda d: d[text].astype(str).str.strip())
            m = tmp.merge(jj[key + ["_q"] + CRIT], on=key + ["_q"], how="left").set_index("item_id")
            J = m.reindex(A.index)
        ok = J[CRIT[0]].notna()
        print(f"{part}: items {len(A)}, matched to a judge score {int(ok.sum())}")
        for c in CRIT:
            for lab, r in (("A vs judge", A[c]), ("B vs judge", B[c])):
                if ok.sum() > 5:
                    rows.append(dict(part=part, pair=lab, criterion=c, **agree(r[ok], J[c][ok])))
            if ok.sum() > 5:
                rows.append(dict(part=part, pair="mean(A,B) vs judge (rounded)", criterion=c,
                                 **agree(np.floor(cons[c][ok] + 0.5), J[c][ok])))
        for who, S in (("A", A), ("B", B)):
            g = S.groupby("model")[CRIT].mean().round(2).assign(part=part, rater=who).reset_index()
            means.append(g)
        if part == "textbook":
            for who, S in (("A", A), ("B", B)):
                g = S.groupby("intended_bloom_level")[CRIT].mean().round(2).assign(part="textbook_by_bloom", rater=who).reset_index()
                means.append(g.rename(columns={"intended_bloom_level": "model"}))
    out = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results" / "human_validation_agreement.csv", index=False)
    pd.concat(means).to_csv(ROOT / "results" / "human_validation_means.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

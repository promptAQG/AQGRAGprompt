#!/usr/bin/env python3
"""LLM-as-judge results from the shipped scores.

Run from the repository root:  python src/evaluation/judge_tables.py

Reads:   data/Evaluation/dataset_LLM_as_a_judge.csv.gz, textbook_LLM_as_a_judge.csv,
         textbook_LLM_as_a_judge_rag_hybrid.csv
Writes:  results/judge_datasets_by_group.csv     mean per dataset, variant, strategy and model
         results/judge_datasets_highest.csv      highest group mean per dimension and dataset
         results/judge_textbook_by_model.csv     mean of the strategy means of each model
         results/judge_textbook_by_strategy.csv  mean over the three general-purpose models
         results/judge_textbook_fitrag.csv       change with FIT-RAG over the five retrievers

The change with FIT-RAG takes the dynamic hybrid pair from textbook_LLM_as_a_judge_rag_hybrid.csv (`references`
prompts) and the other four pairs from textbook_LLM_as_a_judge.csv (`rubric` prompts). The Wilcoxon test is paired
by passage and uses the five pairs of the `rubric` prompts, which share one set of passages and one retrieval setup. Changes are taken between means rounded to two decimals.
"""
import pandas as pd
from scipy.stats import wilcoxon

from common import API_MODELS, DIMENSIONS, EVAL, RETRIEVERS, holm, write


def main():
    d = pd.read_csv(EVAL / "dataset_LLM_as_a_judge.csv.gz", low_memory=False).fillna({"variant": ""})
    grouped = d.groupby(["dataset", "variant", "strategy", "model"])
    groups = grouped[DIMENSIONS].mean()
    groups.insert(0, "n", grouped.size())
    write(groups.round(3).reset_index(), "judge_datasets_by_group.csv")
    highest = groups.groupby("dataset")[DIMENSIONS].max().T.round(2)
    write(highest.rename_axis("dimension").reset_index(), "judge_datasets_highest.csv")
    print(highest.to_string())

    t = pd.read_csv(EVAL / "textbook_LLM_as_a_judge.csv")
    by_model = t.groupby(["model", "strategy"])[DIMENSIONS].mean().groupby("model").mean().round(3)
    write(by_model.reset_index(), "judge_textbook_by_model.csv")
    print(by_model.to_string())

    api = t[t.model.isin(API_MODELS)].copy()
    api["group"] = (api.strategy.where(~api.strategy.str.match(r"RAG_\w+_fitrag$"), "FIT-RAG")
                    .where(lambda s: ~s.str.match(r"RAG_"), "RAG"))
    by_strategy = api.groupby("group")[DIMENSIONS].mean().round(3)
    by_strategy.insert(0, "n", api.groupby("group").size())
    write(by_strategy.reset_index(), "judge_textbook_by_strategy.csv")
    print(by_strategy.to_string())

    # Paired by passage: mean over models, retrievers and question slots, with and without FIT-RAG.
    pairs = api[api.strategy.isin([f"RAG_{r}{s}" for r in RETRIEVERS for s in ("", "_fitrag")])].copy()
    pairs["fitrag"] = pairs.strategy.str.endswith("_fitrag")
    pairs["retriever"] = pairs.strategy.str.replace("_fitrag", "")
    hybrid = pd.read_csv(EVAL / "textbook_LLM_as_a_judge_rag_hybrid.csv")
    shown = pd.concat([pairs[pairs.retriever != "RAG_hybrid"],
                       hybrid.assign(fitrag=hybrid.strategy.str.endswith("_fitrag"), retriever="RAG_hybrid")])
    means = shown.groupby(["fitrag", "retriever"])[DIMENSIONS].mean().round(3)
    means = means.map("{:.2f}".format).astype(float)
    changes = means.loc[True] - means.loc[False]
    rows = []
    for dim in DIMENSIONS:
        change = changes[dim]
        wide = pairs.groupby(["query_id", "fitrag"])[dim].mean().unstack()
        rows.append({"dimension": dim, "mean_change": change.mean(), "queries": len(wide),
                     "p_wilcoxon": wilcoxon(wide[True], wide[False]).pvalue})
    fit = pd.DataFrame(rows)
    fit["p_holm"] = holm(fit.p_wilcoxon)
    write(fit.round(4), "judge_textbook_fitrag.csv")
    print(fit.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

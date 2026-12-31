#!/usr/bin/env python3
"""Reference-based results (BLEU-4, ROUGE-L, METEOR, chrF, BERTScore) from the shipped scores.

Run from the repository root:

    python src/evaluation/automated_metrics.py tables       # means per dataset, strategy and model
    python src/evaluation/automated_metrics.py verify       # score a sample again and compare
    python src/evaluation/automated_metrics.py verify --bertscore --n 200

Reads:   data/Evaluation/*_automated_metrics.csv[.gz]
Writes:  results/metrics_by_strategy_model.csv, metrics_best_configurations.csv,
         squad_clean_metrics.csv, textbook_metrics_by_strategy.csv

Only the first question of each output is scored. BLEU-4 and chrF are on a 0-100 scale, the others on 0-1.
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import API_MODELS, EVAL, METRICS, bootstrap_ci, write


def load(dataset):
    return pd.read_csv(EVAL / f"{dataset}_automated_metrics.csv.gz", low_memory=False)


# ---------------------------------------------------------------- scoring

def lexical_scores(question, references):
    import nltk
    import sacrebleu
    from nltk.translate.meteor_score import meteor_score
    from rouge_score import rouge_scorer
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return {"BLEU4": sacrebleu.sentence_bleu(question, references).score,
            "ROUGEL": max(rouge.score(r, question)["rougeL"].fmeasure for r in references),
            "METEOR": meteor_score([nltk.word_tokenize(r) for r in references], nltk.word_tokenize(question)),
            "ChrF": sacrebleu.sentence_chrf(question, references).score}


def bert_scores(questions, references, rescale=False):
    """BERTScore F1 (roberta-large) against the closest reference. The textbook uses the rescaled score."""
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="roberta-large", lang="en", rescale_with_baseline=rescale)
    rows = [(i, q, r) for i, (q, refs) in enumerate(zip(questions, references)) for r in refs]
    f1 = scorer.score([q for _, q, _ in rows], [r for _, _, r in rows])[2].numpy()
    return pd.Series(f1).groupby([i for i, _, _ in rows]).max().to_numpy()


def score(questions, references, bertscore=True, textbook=False):
    """Score questions against lists of references; with several references the closest one counts."""
    table = pd.DataFrame([lexical_scores(q, r) for q, r in zip(questions, references)])
    if bertscore:
        table["BERTScore"] = bert_scores(questions, references, rescale=textbook)
    return table


def references_of(row):
    value = row.reference_question
    return json.loads(value) if str(value).startswith("[") else [str(value)]


# ---------------------------------------------------------------- tables

def squad_unit_means(squad):
    """Average the records of a passage first, because SQuAD in-context prompts repeat passages."""
    return squad.groupby(["strategy", "model", "passage_id"])[METRICS].mean().reset_index()


def tables():
    eduprobe, khanq, squad = load("eduprobe"), load("khanq"), load("squad")
    khanq = khanq[~khanq.reference_in_prompt | khanq.strategy.isin(["proposed", "RAG"])]
    clean = squad[~squad.same_passage_example & ~squad.encoding_mismatch]
    parts = [eduprobe.assign(dataset="EduProbe " + eduprobe.variant), khanq.assign(dataset="KhanQ"),
             squad_unit_means(clean).assign(dataset="SQuAD")]
    rows = pd.concat(parts, ignore_index=True)
    grouped = rows.groupby(["dataset", "strategy", "model"])
    table = grouped[METRICS].mean().round(4)
    table.insert(0, "n", grouped.BLEU4.count())
    table = table.reset_index()
    write(table, "metrics_by_strategy_model.csv")

    # The SQuAD Proposed prompts cover 153 passages, the other strategies about 1,000 or more, so they are not ranked.
    main = table[~table.strategy.str.endswith("_filtered") &
                 ~((table.dataset == "SQuAD") & (table.strategy == "proposed"))]
    best = []
    for dataset, g in main.groupby("dataset"):
        for metric in METRICS:
            for rank, r in enumerate(g.nlargest(2, metric).itertuples(), start=1):
                best.append((dataset, metric, rank, getattr(r, metric), r.strategy, r.model))
    best = pd.DataFrame(best, columns=["dataset", "metric", "rank", "score", "strategy", "model"])
    write(best, "metrics_best_configurations.csv")
    print(best.to_string(index=False))

    icl = squad_unit_means(clean[clean.strategy.isin(["ICL-3", "ICL-5", "ICL-7"]) & clean.model.isin(API_MODELS)])
    rows = []
    for (model, strategy), g in icl.groupby(["model", "strategy"]):
        low, high = bootstrap_ci(g.BLEU4.dropna())
        rows.append({"model": model, "strategy": strategy, "n_passages": g.BLEU4.count(), "BLEU4_CI_low": low,
                     "BLEU4_CI_high": high, **g[METRICS].mean()})
    icl = pd.DataFrame(rows)[["model", "strategy", "n_passages", "BLEU4", "BLEU4_CI_low", "BLEU4_CI_high",
                              "ROUGEL", "METEOR", "ChrF", "BERTScore"]].round(4)
    write(icl, "squad_clean_metrics.csv")
    print("\nSQuAD, prompts without an example from the target passage\n" + icl.to_string(index=False))

    textbook = pd.read_csv(EVAL / "textbook_automated_metrics.csv")
    family = textbook.strategy.where(~textbook.strategy.str.match(r"RAG_\w+_fitrag$"), "FIT-RAG")
    family = family.where(~family.str.match(r"RAG_"), "RAG").where(~family.str.startswith("RetrievedOnly"), "RetrievedOnly")
    g = textbook.groupby(family)
    result = g[METRICS].mean().round(4)
    result.insert(0, "queries", g.query_id.nunique())
    result.insert(1, "n", g.size())
    write(result.rename_axis("strategy").reset_index(), "textbook_metrics_by_strategy.csv")
    print("\nTextbook, first question against the textbook question\n" + result.to_string())


# ---------------------------------------------------------------- verify

def verify(n, bertscore):
    for dataset in ("eduprobe", "khanq", "squad", "textbook"):
        d = pd.read_csv(EVAL / "textbook_automated_metrics.csv") if dataset == "textbook" else load(dataset)
        d = d.dropna(subset=["question", "reference_question"] + METRICS)
        d = d.sample(min(n, len(d)), random_state=0).reset_index(drop=True)
        again = score([str(q).strip() for q in d.question], [references_of(r) for r in d.itertuples()],
                      bertscore, textbook=dataset == "textbook")
        limits = {"BLEU4": 0.01, "ChrF": 0.01, "ROUGEL": 1e-4, "METEOR": 1e-4, "BERTScore": 2e-3}
        same = {m: f"{np.mean(np.abs(again[m] - d[m]) <= limits[m]):.1%}" for m in again}
        print(f"{dataset:9s} {len(d)} rows, equal to the stored score: {same}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="tables", choices=["tables", "verify"])
    ap.add_argument("--n", type=int, default=300, help="rows per dataset for verify")
    ap.add_argument("--bertscore", action="store_true", help="also verify BERTScore (downloads roberta-large)")
    a = ap.parse_args()
    tables() if a.command == "tables" else verify(a.n, a.bertscore)


if __name__ == "__main__":
    main()

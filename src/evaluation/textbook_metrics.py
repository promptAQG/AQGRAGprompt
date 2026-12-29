#!/usr/bin/env python3
"""Textbook 30-query metrics in one file (R2.2): score the raw outputs, merge, and build the tables.

Subcommands (run from the repository root):

  score-new8  Score the 8 new queries from the raw per-model output CSVs (NOT shipped; see
              docs/DATA_AVAILABILITY.md). -> results/textbook_new8_metrics.csv (+ _summary)
  merge30     Score the original 22 and merge with the 8 into the 30-query table (run score-new8 first;
              raw CSVs not shipped). -> results/textbook_30q_metrics.csv (+ _summary)
  tables      Build the by-model / by-strategy / FIT-RAG summaries from the shipped 30q metrics.
              Reproducible. -> results/textbook_30q_table_{by_model,by_strategy,fitrag}.csv

q1 (first generated question) vs the gold reference; sacrebleu BLEU-4 (exp smoothing) + chrF on 0-100,
stemmed ROUGE-L, NLTK METEOR, roberta-large rescaled BERTScore on 0-1.

Was: textbook_metrics/{score_new8_metrics.py, score_22_merge30.py, make_30q_tables.py}.
"""
import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METS = ["BLEU4", "ROUGEL", "METEOR", "ChrF", "BERTScore"]
LEVELS = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
QA = re.compile(r"(?ms)^\W*Q([1-6])\s*:\s*(?P<q>.*?)\s*^\W*A\1\s*:\s*(?P<a>.*?)(?=^\W*\(?(?:%s)\)?\W*$|^\W*Q[1-6]\s*:|\Z)" % "|".join(LEVELS + ["Analyse"]))


def parse_q1(text):
    found = {int(m.group(1)): m.group("q").strip() for m in QA.finditer(text or "")}
    return found.get(1)


def first_q(t):
    t = (t or "").replace("*", "").replace("`", "")
    out = []
    for q in re.findall(r"([^?\n]*\?)", t):
        q = q.strip(" \n:-\"")
        if len(q) > 12:
            out.append(re.split(r":\s*\n*|\n", q)[-1].strip())
    return out[0] if out else t.strip()


def _scorers():
    """Load the four lexical metrics + a rescaled roberta-large BERTScorer (lazy; heavy imports)."""
    import sacrebleu
    from bert_score import BERTScorer
    from nltk.tokenize import word_tokenize
    from nltk.translate.meteor_score import meteor_score
    from rouge_score import rouge_scorer
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    lexical = [("BLEU4", lambda h, r: sacrebleu.sentence_bleu(h, [r], smooth_method="exp").score),
               ("ROUGEL", lambda h, r: rs.score(r, h)["rougeL"].fmeasure),
               ("METEOR", lambda h, r: meteor_score([word_tokenize(r)], word_tokenize(h))),
               ("ChrF", lambda h, r: sacrebleu.sentence_chrf(h, [r]).score)]
    bert = BERTScorer(model_type="roberta-large", lang="en", rescale_with_baseline=True, device="cpu")
    return lexical, bert


# ==============================================================================================
# score-new8  (was score_new8_metrics.py) -- raw per-model CSVs, NOT shipped
# ==============================================================================================
def _extract_new8(model, cond, text):
    if model in ("gpt4o", "gemini", "llama"):
        if cond == "simple":
            return first_q(text)
        q = parse_q1(text)
        return q if q else first_q(text)
    if model == "flan_t5":
        return first_q(text)
    if model == "t5_finetuned":
        m = re.search(r"Q1\s*\(Factual\):\s*(.*?)\s*A1:", text or "", flags=re.S)
        return m.group(1).strip() if m else first_q(text)


def score_new8():
    warnings.filterwarnings("ignore")
    refs = pd.read_csv(f"{ROOT}/results/textbook_new_queries_8.csv", dtype=str).set_index("question_id")["question"].to_dict()

    L = pd.read_csv(f"{ROOT}/results/textbook_new_prompts_long_176.csv", dtype=str)
    L["qid"] = L.call_id.str.extract(r"(Q\d{3})")
    L["cond"] = L.call_id.str.replace(r"^(OPT_)?TB_Q\d{3}_", "", regex=True)

    api = {"gpt4o": (f"{ROOT}/results/gpt4o_new8_176.csv", "gpt4o_output"),
           "gemini": (f"{ROOT}/results/textbook_gemini_outputs 176 (3).csv", "gemini_output"),
           "llama": (f"{ROOT}/results/llama_new8_176_hf (1).csv", "llama_output")}

    rows = []
    for model, (f, col) in api.items():
        d = pd.read_csv(f, dtype=str).fillna("")
        m = L.merge(d[["call_id", col]], on="call_id", how="left")
        for _, r in m.iterrows():
            q = _extract_new8(model, r.cond, r[col])
            rows.append(dict(query_id=r.qid, model=model, condition=r.cond, gen_q=q or "", ref=refs[r.qid]))

    loc = pd.read_csv(f"{ROOT}/results/textbook_new_local_t5_outputs_16.csv", dtype=str).fillna("")
    for _, r in loc.iterrows():
        q = _extract_new8(r.model, "local_single_question", r.output)
        rows.append(dict(query_id=r.query_id, model=r.model, condition="local_single_question", gen_q=q or "", ref=refs[r.query_id]))

    df = pd.DataFrame(rows)
    print("rows:", len(df), "| empty gen_q:", int(df.gen_q.str.len().eq(0).sum()))

    lexical, bert = _scorers()
    for name, fn in lexical:
        vals = []
        for h, r in zip(df.gen_q, df.ref):
            try:
                vals.append(fn(str(h), str(r)) if h else float("nan"))
            except Exception:
                vals.append(float("nan"))
        df[name] = vals
    mask = df.gen_q.str.len().gt(0)
    _, _, F1 = bert.score(df.loc[mask, "gen_q"].tolist(), df.loc[mask, "ref"].tolist(), batch_size=64)
    df["BERTScore"] = float("nan")
    df.loc[mask, "BERTScore"] = F1.tolist()

    df.to_csv(f"{ROOT}/results/textbook_new8_metrics.csv", index=False, encoding="utf-8")
    summ = df.groupby(["condition", "model"])[METS].mean().round(4).reset_index()
    summ.to_csv(f"{ROOT}/results/textbook_new8_metrics_summary.csv", index=False, encoding="utf-8")
    print("\n=== overall mean by model ===")
    print(df.groupby("model")[METS].mean().round(3).to_string())
    print("\nwrote results/textbook_new8_metrics.csv (", len(df), "rows ) + _summary.csv")


# ==============================================================================================
# merge30  (was score_22_merge30.py) -- scores the original 22 and merges with the 8
# ==============================================================================================
_CLEAN17 = {"RAG_bm25", "RAG_dense", "RAG_hybrid", "RAG_rrf", "RAG_reranked",
            "RAG_bm25_fitrag", "RAG_dense_fitrag", "RAG_hybrid_fitrag", "RAG_rrf_fitrag", "RAG_reranked_fitrag",
            "Hybrid", "Hybrid_fitrag",
            "RetrievedOnly_bm25", "RetrievedOnly_dense", "RetrievedOnly_hybrid", "RetrievedOnly_rrf", "RetrievedOnly_reranked"}


def merge30():
    warnings.filterwarnings("ignore")
    refs = pd.read_csv(f"{ROOT}/results/textbook_selected_30.csv", dtype=str).set_index("question_id")["question"].to_dict()

    # ---- 22 from 377 (API) : 17 conditions, q1 = Remember ----
    rows = []
    for model in ["gpt4o", "gemini", "llama"]:
        d = pd.read_csv(f"{ROOT}/analysis/textbook_{model}_outputs.csv", dtype=str).fillna("")
        col = f"{model}_output"
        for _, r in d.iterrows():
            if r.condition not in _CLEAN17:
                continue
            qid = re.search(r"(Q\d+)", r.call_id).group(1)
            q = parse_q1(r[col]) or first_q(r[col])
            rows.append(dict(query_id=qid, model=model, condition=r.condition, gen_q=q or "", ref=refs[qid], set="orig22"))
    # ---- 22 local ----
    loc = pd.read_csv(f"{ROOT}/analysis/textbook_local_t5_outputs.csv", dtype=str).fillna("")
    for _, r in loc.iterrows():
        qid = re.search(r"(Q\d+)", r.call_id).group(1)
        if r.model == "t5_finetuned":
            m = re.search(r"Q1\s*\(Factual\):\s*(.*?)\s*A1:", r.output, flags=re.S)
            q = m.group(1).strip() if m else first_q(r.output)
        else:
            q = first_q(r.output)
        rows.append(dict(query_id=qid, model=r.model, condition="local_single_question", gen_q=q or "", ref=refs[qid], set="orig22"))
    d22 = pd.DataFrame(rows)
    print("22-side rows:", len(d22), "| conditions:", d22.condition.nunique(), "| queries:", d22.query_id.nunique())

    # metrics
    lexical, bert = _scorers()
    for name, fn in lexical:
        d22[name] = [(fn(str(h), str(r)) if h else float("nan")) for h, r in zip(d22.gen_q, d22.ref)]
    mask = d22.gen_q.str.len().gt(0)
    _, _, F1 = bert.score(d22.loc[mask, "gen_q"].tolist(), d22.loc[mask, "ref"].tolist(), batch_size=64)
    d22["BERTScore"] = float("nan"); d22.loc[mask, "BERTScore"] = F1.tolist()

    # merge with the 8 (already scored)
    d8 = pd.read_csv(f"{ROOT}/results/textbook_new8_metrics.csv")
    d8["set"] = "new8"
    allm = pd.concat([d22[["query_id", "model", "condition", "set", "gen_q", "ref"] + METS],
                      d8[["query_id", "model", "condition", "set", "gen_q", "ref"] + METS]], ignore_index=True)
    allm.to_csv(f"{ROOT}/results/textbook_30q_metrics.csv", index=False, encoding="utf-8")
    # summary: mean by condition x model with coverage
    summ = allm.groupby(["condition", "model"]).agg(nq=("query_id", "nunique"),
                                                     **{m: (m, "mean") for m in METS}).round(4).reset_index()
    summ.to_csv(f"{ROOT}/results/textbook_30q_metrics_summary.csv", index=False, encoding="utf-8")
    cov = allm.groupby("condition").query_id.nunique()
    print("\nconditions with 30 queries:", int((cov == 30).sum()), "| with 8:", int((cov == 8).sum()))
    print("\n=== by model (30-query clean conditions only) ===")
    clean = allm[allm.condition.isin(_CLEAN17 | {'local_single_question'})]
    print(clean.groupby("model")[METS].mean().round(3).to_string())
    print("\nwrote results/textbook_30q_metrics.csv (", len(allm), "rows) + _summary.csv")


# ==============================================================================================
# tables  (was make_30q_tables.py) -- reproducible from the shipped 30q metrics
# ==============================================================================================
def _strat_group(c):
    if c == "local_single_question":
        return "Local (single-Q)"
    if c == "Hybrid":
        return "Hybrid (ICL+RAG)"
    if c == "Hybrid_fitrag":
        return "Hybrid+FIT-RAG"
    if c.startswith("RetrievedOnly"):
        return "Retrieved-only"
    if c.endswith("_fitrag"):
        return "FIT-RAG"
    if c.startswith("RAG_"):
        return "RAG"
    if c == "simple":
        return "Simple zero-shot"
    if c == "proposed":
        return "Proposed (Bloom)"
    if c.startswith("ICL"):
        return c.replace("ICL", "ICL-")
    return c


def tables():
    d = pd.read_csv(f"{ROOT}/results/textbook_30q_metrics.csv")
    d["group"] = d.condition.map(_strat_group)

    # ---- Table A: by MODEL (over all 30q conditions each model has) ----
    cov = d.groupby("condition").query_id.nunique()
    full = set(cov[cov == 30].index)
    dm = d[d.condition.isin(full)]
    by_model = dm.groupby("model").agg(nq=("query_id", "nunique"), n=("query_id", "size"),
                                       **{m: (m, "mean") for m in METS}).round(3).reset_index()
    by_model.to_csv(f"{ROOT}/results/textbook_30q_table_by_model.csv", index=False)

    # ---- Table B: by STRATEGY GROUP ----
    by_strat = d.groupby("group").agg(nq=("query_id", "nunique"), n=("query_id", "size"),
                                      **{m: (m, "mean") for m in METS}).round(3).reset_index()
    order = ["Simple zero-shot", "Proposed (Bloom)", "ICL-3", "ICL-5", "ICL-7", "RAG", "FIT-RAG",
             "Hybrid (ICL+RAG)", "Hybrid+FIT-RAG", "Retrieved-only", "Local (single-Q)"]
    by_strat["o"] = by_strat.group.map(lambda g: order.index(g) if g in order else 99)
    by_strat = by_strat.sort_values("o").drop(columns="o").reset_index(drop=True)
    by_strat.to_csv(f"{ROOT}/results/textbook_30q_table_by_strategy.csv", index=False)

    # ---- Table C: FIT-RAG delta per retriever (30q) ----
    rows = []
    pairs = [("RAG_bm25", "RAG_bm25_fitrag"), ("RAG_dense", "RAG_dense_fitrag"),
             ("RAG_hybrid", "RAG_hybrid_fitrag"), ("RAG_rrf", "RAG_rrf_fitrag"),
             ("RAG_reranked", "RAG_reranked_fitrag"), ("Hybrid", "Hybrid_fitrag")]
    for base, fit in pairs:
        b = d[d.condition == base]; f = d[d.condition == fit]
        r = {"retriever": base}
        for m in METS:
            r[f"{m}_RAG"] = round(b[m].mean(), 3); r[f"{m}_FITRAG"] = round(f[m].mean(), 3)
            r[f"{m}_delta"] = round(f[m].mean() - b[m].mean(), 3)
        rows.append(r)
    fitrag = pd.DataFrame(rows)
    fitrag.to_csv(f"{ROOT}/results/textbook_30q_table_fitrag.csv", index=False)

    pd.set_option("display.width", 200)
    print("=== BY MODEL (30q, 18 full conditions) ===")
    print(by_model.to_string(index=False))
    print("\n=== BY STRATEGY GROUP (nq = query coverage) ===")
    print(by_strat.to_string(index=False))
    print("\n=== FIT-RAG delta per retriever (30q): BLEU4 & BERTScore ===")
    print(fitrag[["retriever", "BLEU4_RAG", "BLEU4_FITRAG", "BLEU4_delta", "BERTScore_RAG", "BERTScore_FITRAG", "BERTScore_delta"]].to_string(index=False))
    print("\nwrote textbook_30q_table_{by_model,by_strategy,fitrag}.csv")


def main():
    ap = argparse.ArgumentParser(description="Textbook 30-query metrics (score-new8 / merge30 / tables).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("score-new8", help="score the 8 new queries (raw CSVs not shipped)")
    sub.add_parser("merge30", help="score the original 22 and merge into the 30-query table")
    sub.add_parser("tables", help="build the by-model/by-strategy/FIT-RAG tables (reproducible)")
    a = ap.parse_args()
    if a.cmd == "score-new8":
        score_new8()
    elif a.cmd == "merge30":
        merge30()
    elif a.cmd == "tables":
        tables()


if __name__ == "__main__":
    main()

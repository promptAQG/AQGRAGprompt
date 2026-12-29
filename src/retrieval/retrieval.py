#!/usr/bin/env python3
"""Textbook retrieval: all five retrievers in one file (reviewer comment R1.3).

The five mechanisms that select the background passages placed in the RAG / FIT-RAG
prompts: BM25, dense E5 (FAISS), query-adaptive (dynamic) hybrid, RRF, and
cross-encoder reranking of the dynamic-hybrid candidates. Scoring follows
Retrieval_Real_E5_CrossEncoder.ipynb (the notebook that produced the reported table).
Real models only -- there is no offline fallback.

Run from the repository root:

    python src/retrieval/retrieval.py evaluate     # reproduce results/retrieval_metrics.csv (+ timing, top5)
    python src/retrieval/retrieval.py background    # the actual background passages each retriever puts in the prompts
    python src/retrieval/retrieval.py all           # both (default)

Needs: sentence-transformers, faiss-cpu.
Inputs:  data/retrieval/{chunks,queries}.csv
Writes:  results/retrieval_metrics.csv, retrieval_timing.csv, retrieval_top5.csv      (evaluate)
         results/retrieval_background_passages.csv                                     (background)
"""
import argparse
import math
import platform
import re
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "data" / "retrieval", ROOT / "results"
DENSE_MODEL = "intfloat/e5-small-v2"
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEPTH, K, REPEATS = 50, 5, 5


def tokenize(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def minmax(results):
    if not results:
        return {}
    values = [r["score"] for r in results]
    lo, hi = min(values), max(values)
    return {r["chunk_id"]: 1.0 if hi == lo else (r["score"] - lo) / (hi - lo) for r in results}


class BM25:
    def __init__(self, items, k1=1.5, b=0.75):
        self.items, self.k1, self.b = items, k1, b
        docs = [tokenize(it["corpus"]) for it in items]
        self.N = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean())
        df = {}
        for d in docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1.0 + (self.N - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tfs = []
        for d in docs:
            tf = {}
            for t in d:
                tf[t] = tf.get(t, 0) + 1
            self.tfs.append(tf)

    def specificity(self, query):
        toks = tokenize(query)
        return sum(self.idf.get(t, 0.0) for t in toks) / len(toks) if toks else 0.0

    def retrieve(self, query, k):
        q = tokenize(query)
        scores = np.zeros(self.N, dtype=np.float32)
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1.0 - self.b + self.b * (float(self.doc_len[i]) / (self.avgdl + 1e-9)))
            scores[i] = sum(self.idf[t] * (tf[t] * (self.k1 + 1.0)) / (tf[t] + norm + 1e-9) for t in q if t in tf)
        return [{**self.items[i], "score": float(scores[i])} for i in np.argsort(scores)[::-1][:k]]


class Dense:
    def __init__(self, items, model):
        self.items, self.model = items, model
        emb = model.encode([f"passage: {it['corpus']}" for it in items], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(emb)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def retrieve(self, query, k):
        q = self.model.encode([f"query: {query}"], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(q)
        scores, ids = self.index.search(q, min(k, len(self.items)))
        return [{**self.items[i], "score": float(s)} for s, i in zip(scores[0], ids[0])]


def dynamic_hybrid(bm25, dense, query, k):
    sparse, semantic = bm25.retrieve(query, DEPTH), dense.retrieve(query, DEPTH)
    s, d = minmax(sparse), minmax(semantic)
    # BM25 weight from query-term specificity, centred on the corpus median IDF and clipped to [0.15, 0.85]
    # (as in Retrieval_Real_E5_CrossEncoder.ipynb, which produced the reported table).
    known = [bm25.idf[t] for t in tokenize(query) if t in bm25.idf]
    if known:
        spec = float(np.mean(known)) - float(np.median(list(bm25.idf.values())))
        alpha = min(0.85, max(0.15, 1.0 / (1.0 + math.exp(-spec))))
    else:
        alpha = 0.5
    lookup = {r["chunk_id"]: r for r in sparse + semantic}
    fused = [{**r, "score": alpha * s.get(c, 0.0) + (1 - alpha) * d.get(c, 0.0)} for c, r in lookup.items()]
    return sorted(fused, key=lambda r: r["score"], reverse=True)[:k]


def rrf(bm25, dense, query, k, constant=60):
    scores, lookup = {}, {}
    for results in (bm25.retrieve(query, DEPTH), dense.retrieve(query, DEPTH)):
        for rank, r in enumerate(results, start=1):
            scores[r["chunk_id"]] = scores.get(r["chunk_id"], 0.0) + 1.0 / (constant + rank)
            lookup.setdefault(r["chunk_id"], r)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
    return [{**lookup[c], "score": s} for c, s in ranked]


def rerank(ce, query, candidates):
    scores = ce.predict([[query, c["text"]] for c in candidates], show_progress_bar=False)
    return [{**candidates[i], "score": float(scores[i])} for i in np.argsort(scores)[::-1]]


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, time.perf_counter() - start


# ----------------------------------------------------------------------------------------------
# shared setup -- load the corpus + models and build every retriever once
# ----------------------------------------------------------------------------------------------
def build(collect_timing=False):
    chunks = pd.read_csv(DATA / "chunks.csv", dtype=str).fillna("")
    # Index the chunk text only: this reproduces the reported dense scores (title + text does not).
    items = [{"chunk_id": r.chunk_id, "text": r.text, "corpus": r.text.strip(),
              "chapter": r.chapter, "section": r.section, "title": r.title} for r in chunks.itertuples()]
    queries = pd.read_csv(DATA / "queries.csv", dtype=str)

    timing = []
    if collect_timing:
        model, load_dense = timed(SentenceTransformer, DENSE_MODEL)
        ce, load_ce = timed(CrossEncoder, CE_MODEL)
        timing = [{"step": "load E5 model", "mean_s": load_dense, "runs": 1},
                  {"step": "load cross-encoder", "mean_s": load_ce, "runs": 1}]
        Dense(items, model)  # warm-up
        for name, mk in [("index BM25", lambda: BM25(items)), ("index dense (encode + FAISS)", lambda: Dense(items, model))]:
            seconds = [timed(mk)[1] for _ in range(REPEATS)]
            timing.append({"step": name, "mean_s": np.mean(seconds), "median_s": np.median(seconds), "runs": REPEATS})
    else:
        model = SentenceTransformer(DENSE_MODEL)
        ce = CrossEncoder(CE_MODEL)

    bm25, dense = BM25(items), Dense(items, model)
    retrievers = {
        "bm25": lambda q: bm25.retrieve(q, DEPTH),
        "dense": lambda q: dense.retrieve(q, DEPTH),
        "hybrid": lambda q: dynamic_hybrid(bm25, dense, q, DEPTH),
        "rrf": lambda q: rrf(bm25, dense, q, DEPTH),
        "reranked": lambda q: rerank(ce, q, dynamic_hybrid(bm25, dense, q, DEPTH)),
    }
    return items, queries, retrievers, timing


# ----------------------------------------------------------------------------------------------
# evaluate  -  reproduce results/retrieval_metrics.csv, retrieval_timing.csv, retrieval_top5.csv
# ----------------------------------------------------------------------------------------------
def evaluate():
    items, queries, retrievers, timing = build(collect_timing=True)
    metrics, top = [], []
    for name, retrieve in retrievers.items():
        retrieve(queries.question.iloc[0])  # warm-up
        seconds = []
        for repeat in range(REPEATS):
            for q in queries.itertuples():
                results, elapsed = timed(retrieve, q.question)
                seconds.append(elapsed)
                if repeat:
                    continue
                gold = set(q.gold.split(";"))
                ids = [r["chunk_id"] for r in results]
                hits = [int(c in gold) for c in ids]
                ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), K)))
                metrics.append({"retriever": name, "query_id": q.query_id,
                                "nDCG@5": sum(h / math.log2(i + 2) for i, h in enumerate(hits[:K])) / ideal,
                                "R@5": sum(hits[:K]) / len(gold), "Hit@5": int(any(hits[:K])),
                                "MRR": next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0),
                                "nDCG@1": hits[0]})
                top.append({"retriever": name, "query_id": q.query_id, "top5": ";".join(ids[:K])})
        timing.append({"step": f"query {name}", "mean_s": np.mean(seconds), "median_s": np.median(seconds),
                       "p95_s": np.quantile(seconds, 0.95), "runs": len(seconds)})

    OUT.mkdir(exist_ok=True)
    per_query = pd.DataFrame(metrics)
    summary = per_query.groupby("retriever", sort=False)[["nDCG@5", "R@5", "Hit@5", "MRR", "nDCG@1"]].mean()
    summary.round(4).to_csv(OUT / "retrieval_metrics.csv")
    timing = pd.DataFrame(timing).assign(machine=f"{platform.processor()} (CPU), {platform.system()}")
    timing.round(5).to_csv(OUT / "retrieval_timing.csv", index=False)
    top = pd.DataFrame(top)
    top.to_csv(OUT / "retrieval_top5.csv", index=False)

    print(f"chunks={len(items)} queries={len(queries)}\n")
    print(summary.round(4).to_string())
    wide = top.pivot(index="query_id", columns="retriever", values="top5")
    print(f"\nqueries where reranked top-5 differs from hybrid: {(wide.reranked != wide.hybrid).sum()}/{len(wide)}\n")
    print(timing.drop(columns="machine").round(4).to_string(index=False))
    print("\n" + timing.machine.iloc[0])


# ----------------------------------------------------------------------------------------------
# background  -  the actual passages each retriever places in the RAG / FIT-RAG prompts
# ----------------------------------------------------------------------------------------------
def background(k=K, only=None):
    """Top-k background passages per query, per retriever -- the context block fed to the prompt.

    Writes results/retrieval_background_passages.csv (one row per retrieved passage, with its
    full text), so the exact background given to the generator for every query is reproducible.
    """
    items, queries, retrievers, _ = build(collect_timing=False)
    if only:
        retrievers = {only: retrievers[only]}
    rows = []
    for name, retrieve in retrievers.items():
        for q in queries.itertuples():
            for rank, r in enumerate(retrieve(q.question)[:k], start=1):
                rows.append({"retriever": name, "query_id": q.query_id, "question": q.question,
                             "rank": rank, "chunk_id": r["chunk_id"], "chapter": r["chapter"],
                             "section": r["section"], "title": r["title"],
                             "score": round(r["score"], 4), "text": r["text"]})
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "retrieval_background_passages.csv", index=False)
    print(f"chunks={len(items)} queries={len(queries)} retrievers={list(retrievers)} k={k}")
    print(f"wrote {len(df)} passage rows -> {OUT / 'retrieval_background_passages.csv'}")
    # show one worked example: the k passages the reranked (best) retriever supplies for the first query
    show = only or ("reranked" if "reranked" in retrievers else list(retrievers)[0])
    ex = df[(df.retriever == show) & (df.query_id == queries.query_id.iloc[0])]
    print(f"\nexample -- {show} background for {queries.query_id.iloc[0]} "
          f"({queries.question.iloc[0]!r}):")
    for r in ex.itertuples():
        print(f"  [{r.rank}] {r.chunk_id} ({r.title[:40]}): {r.text[:90]}...")


def main():
    ap = argparse.ArgumentParser(description="Textbook retrieval: five retrievers, one file (R1.3).")
    ap.add_argument("task", nargs="?", default="all", choices=["all", "evaluate", "background"],
                    help="which step to run")
    ap.add_argument("--k", type=int, default=K, help="passages per query for 'background' (default 5)")
    ap.add_argument("--retriever", default=None,
                    choices=["bm25", "dense", "hybrid", "rrf", "reranked"],
                    help="restrict 'background' to one retriever (default: all five)")
    a = ap.parse_args()
    if a.task in ("all", "evaluate"):
        evaluate()
    if a.task in ("all", "background"):
        if a.task == "all":
            print("\n" + "=" * 70 + "\nBackground passages placed in the prompts\n" + "=" * 70)
        background(k=a.k, only=a.retriever)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the textbook prompts from the corpus: Simple, Proposed, RAG, FIT-RAG and retrieved-only.

Run from the repository root:

    python src/build_textbook_prompts.py            # write results/textbook_prompts_built.csv
    python src/build_textbook_prompts.py --check    # also compare with data/generation_prompts/

The target passage is the gold section of the query (all of them when a query has several). The background
is the top five chunks of each retriever with the gold sections left out. The ICL and Hybrid
prompts also need the in-context examples; those prompts are shipped complete in data/generation_prompts/textbook_prompts.csv.gz.

FIT-RAG splits every background chunk into windows of two sentences and ranks the windows by E5 similarity
to the query. The 30 queries form two groups:

    22 queries      FIT-RAG keeps the three best windows; the retrieved-only passage is the retriever's
                    top five chunks
    8 queries       FIT-RAG keeps windows until the next one would exceed 800 characters; the
    (BUDGET_GROUP)  retrieved-only passage is the best chunk outside the gold section

Needs: sentence-transformers, faiss-cpu.   Reads: data/retrieval/, src/templates/.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "retrieval"))

TOP_K = 5
WINDOW_SENTENCES = 2
CHAR_BUDGET = 800
TOP_WINDOWS = 3
BUDGET_GROUP = {"Q006", "Q017", "Q025", "Q039", "Q045", "Q063", "Q086", "Q107"}
NO_BACKGROUND = "- (no additional retrieved paragraphs)"


def fit_rag(model, query, chunks, window=WINDOW_SENTENCES, budget=None, top=None):
    """Return the background windows kept by FIT-RAG, most relevant first."""
    windows = []
    for text in chunks:
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        for i in range(0, len(sentences), window):
            joined = " ".join(sentences[i:i + window]).strip()
            if joined and joined not in windows:
                windows.append(joined)
    if not windows:
        return []
    w = model.encode([f"passage: {x}" for x in windows], normalize_embeddings=True, convert_to_numpy=True)
    q = model.encode([f"query: {query}"], normalize_embeddings=True, convert_to_numpy=True)[0]
    kept, used = [], 0
    for i in np.argsort(-(w @ q))[:top]:
        if budget and kept and used + len(windows[i]) > budget:
            break
        kept.append(windows[i])
        used += len(windows[i])
    return kept


def bullets(texts):
    return "\n".join("- " + t for t in texts) if texts else NO_BACKGROUND


def build_prompts():
    import retrieval
    items, queries, retrievers, _ = retrieval.build()
    text_of = {it["chunk_id"]: it["text"] for it in items}
    template = {p.stem: p.read_text(encoding="utf-8") for p in (HERE / "templates").glob("*.txt")}
    model = retrieval.LOADED["dense"]
    rows = []
    for q in queries.itertuples():
        gold = q.gold.split(";")
        passage = "\n\n".join(text_of[c] for c in gold)
        in_budget_group = q.query_id in BUDGET_GROUP
        limit = {"budget": CHAR_BUDGET} if in_budget_group else {"top": TOP_WINDOWS}
        fill = lambda name, body=passage, background="": (
            template[name].replace("{BACKGROUND}", background).replace("{PASSAGE}", body))
        rows += [(q.query_id, "simple", fill("simple", passage.rstrip("."))), (q.query_id, "proposed", fill("proposed"))]
        for name, retrieve in retrievers.items():
            found = retrieve(q.question)
            chunks = [r["text"] for r in found if r["chunk_id"] not in gold][:TOP_K]
            only = chunks[0] if in_budget_group else "\n\n".join(r["text"] for r in found[:TOP_K])
            rows.append((q.query_id, f"RAG_{name}", fill("rag", background=bullets(chunks))))
            rows.append((q.query_id, f"RAG_{name}_fitrag",
                         fill("rag", background=bullets(fit_rag(model, q.question, chunks, **limit)))))
            rows.append((q.query_id, f"RetrievedOnly_{name}", fill("proposed", body=only)))
    return pd.DataFrame(rows, columns=["query_id", "strategy", "prompt"])


def check(built):
    shipped = pd.read_csv(ROOT / "data" / "generation_prompts" / "textbook_prompts.csv.gz")
    shipped = shipped[shipped.evaluation == "references"]
    both = built.merge(shipped, on=["query_id", "strategy"], suffixes=("", "_shipped"))
    squash = lambda s: s.str.replace("_x000D_", "").str.split().str.join(" ")
    both["same"] = squash(both.prompt) == squash(both.prompt_shipped)
    print("\nBuilt prompts equal to the shipped prompts (spacing ignored):")
    print(both.groupby("strategy").same.agg(["sum", "size"]).rename(columns={"sum": "same", "size": "compared"}).to_string())
    return both


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the shipped prompts")
    a = ap.parse_args()
    built = build_prompts()
    out = ROOT / "results" / "textbook_prompts_built.csv"
    out.parent.mkdir(exist_ok=True)
    built.to_csv(out, index=False)
    print(f"wrote {out.relative_to(ROOT)} ({len(built)} prompts)")
    if a.check:
        check(built)


if __name__ == "__main__":
    main()

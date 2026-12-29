#!/usr/bin/env python3
"""
End-to-end pipeline for the history-textbook corpus (kept separate from the benchmark datasets).

Same chain, run only for the Balbharati Grade 6 History corpus:

    original data  ->  (retrieval + templates)  ->  prompts  ->  generation  ->  evaluation  ->  significance

The *only* input to the generation stage is the shipped, fully-assembled prompt file:

    data/generation_prompts/textbook_prompts.csv    (prompt_id, strategy, prompt)

That file is the full 30-query sample (30 queries x 17 strategies = 510 prompts); the retrieved
background and in-context examples are already baked into each `prompt`. Generation reads nothing
else - no plan workbook, no retrieval index, no source workbook, no intermediate "split" CSV.

The textbook has no reference questions, so the primary evaluation is a six-dimension reference-free
LLM-as-judge rubric (grammaticality, relevance, complexity, answerability, faithfulness, usefulness,
each 1-5). An optional reference-based check against the textbook's own terse reference questions is
available via --references (original-data input to the evaluate stage only).

The two small task-specific models (FLAN-T5-large, fine-tuned T5) are reported separately and lie near
the rubric floor; on the textbook they receive a single passage-first question prompt per passage (the
passage is the `simple`-strategy prompt in the file), not the 17 strategies. The hosted models
(GPT-4o, Gemini, Llama) run across all 17 strategies.

Stages:  prompts | generate | evaluate | significance      (see src/pipeline_datasets.py for key/env setup)

Usage
-----
    python src/pipeline_textbook.py --stage all
    python src/pipeline_textbook.py --stage generate --execute --models gemini --limit 5
    python src/pipeline_textbook.py --stage evaluate --execute          # reference-free judge
    python src/pipeline_textbook.py --stage significance --execute
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))   # reuse the shared provider/generation helpers

# Shared generation machinery (hosted providers, local transformers, logging) lives in the datasets
# pipeline; the textbook-specific logic (reference-free judging, single-question locals, FIT-RAG delta)
# is all below and kept in this separate file.
import pipeline_datasets as pd_pipe   # noqa: E402

PROMPT_FILE = ROOT / "data" / "generation_prompts" / "textbook_prompts.csv"
OUT_DIR = ROOT / "results" / "generation_outputs" / "textbook"
EVAL_DIR = ROOT / "results" / "pipeline"

API_MODELS = ["gpt4o", "gemini", "llama"]
LOCAL_MODELS = ["flan_t5", "t5_finetuned"]
RUBRIC = ["grammaticality", "relevance", "complexity", "answerability", "faithfulness", "usefulness"]
JUDGE_MODEL = "gpt-5.5-2026-04-23"


def load_prompts() -> pd.DataFrame:
    if not PROMPT_FILE.exists():
        sys.exit(f"missing prompt file: {PROMPT_FILE}")
    df = pd.read_csv(PROMPT_FILE, dtype=str).fillna("")
    if not {"prompt_id", "strategy", "prompt"} <= set(df.columns):
        sys.exit(f"{PROMPT_FILE.name} must have prompt_id, strategy, prompt")
    return df


def query_of(prompt_id: str) -> str:
    """TB_Q001_simple -> Q001 (the query identifier encoded in prompt_id)."""
    import re
    m = re.search(r"(Q\d+)", prompt_id)
    return m.group(1) if m else prompt_id


# ---------------------------------------------------------------- prompts

def stage_prompts(execute) -> None:
    df = load_prompts()
    nq = df["prompt_id"].map(query_of).nunique()
    print(f"  textbook  {len(df)} prompts | {df['strategy'].nunique()} strategies | {nq} queries")
    for s, n in sorted(df["strategy"].value_counts().items()):
        print(f"      {s:28s} {n}")
    print("  (reference-free corpus; prompts built upstream by the real retrieval stack + Bloom templates)")


# ---------------------------------------------------------------- generate

def stage_generate(execute, args) -> None:
    df = load_prompts()
    for m in args.models:
        if not execute:
            if m in LOCAL_MODELS:
                print(f"  [textbook/{m}] would run one passage-first single-question prompt per passage "
                      f"(from the `simple` rows) via local transformers -> {OUT_DIR}/calls_{m}.jsonl")
            else:
                print(f"  [textbook/{m}] would read {PROMPT_FILE.name} ({len(df)} prompts) via hosted API "
                      f"-> {OUT_DIR}/calls_{m}.jsonl")
            continue
        if m in LOCAL_MODELS:
            _generate_local_singleq(m, df, args)
        else:
            pd_pipe._generate_api("textbook", m, df, args)


def _generate_local_singleq(model, df, args):
    """Local T5/FLAN on the textbook: one single-question prompt per distinct passage.

    The passage is taken from the `simple`-strategy prompt (passage-only), so no extra input file is
    needed - still only the shipped prompt file. Outputs land beside the hosted-model logs.
    """
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
    except ImportError as exc:
        print(f"  [textbook/{model}] skipped: transformers/torch not available ({exc})")
        return
    passages = df[df["strategy"] == "simple"][["prompt_id", "prompt"]]
    if passages.empty:
        print(f"  [textbook/{model}] skipped: no `simple` rows to take passages from")
        return
    model_id = pd_pipe.LOCAL_IDS[model]
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype="auto")
    pipe = pipeline("text2text-generation", model=mdl, tokenizer=tok,
                    device=0 if torch.cuda.is_available() else -1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / f"calls_{model}.jsonl"
    done = set(pd_pipe._read_log(log_path))
    kw = dict(max_new_tokens=pd_pipe.LOCAL_DECODE["max_new_tokens"], num_beams=pd_pipe.LOCAL_DECODE["num_beams"],
              truncation=True, max_length=pd_pipe.LOCAL_DECODE["max_input_tokens"])
    rows = [r for r in passages.itertuples() if f"{r.prompt_id}:{model}" not in done]
    if args.limit:
        rows = rows[: args.limit]
    print(f"  [textbook/{model}] {len(rows)} passages on {'GPU' if torch.cuda.is_available() else 'CPU'}", flush=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        for r in rows:
            o = pipe(r.prompt, **kw)
            text = (o[0].get("generated_text") or o[0].get("summary_text") or "").strip()
            rec = {"prompt_id": f"{r.prompt_id}:{model}", "dataset": "textbook", "model": model,
                   "model_requested": model_id, "strategy": "local_single_question",
                   "prompt_sha1": pd_pipe._sha(r.prompt), "status": "ok" if text else "failed",
                   "text": text, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()


# ---------------------------------------------------------------- evaluate (reference-free judge)

def load_outputs() -> pd.DataFrame:
    rows = []
    if OUT_DIR.exists():
        for path in sorted(OUT_DIR.glob("calls_*.jsonl")):
            for pid, rec in pd_pipe._read_log(path).items():
                if rec.get("status") in ("ok", "truncated"):
                    qs = pd_pipe.parse_questions(rec.get("text", ""))
                    rows.append({"prompt_id": pid, "query": query_of(pid), "model": rec["model"],
                                 "strategy": rec.get("strategy", ""), "question": qs[0] if qs else "",
                                 "n_questions": len(qs)})
    return pd.DataFrame(rows)


def stage_evaluate(execute, args) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    outputs = load_outputs()
    if outputs.empty:
        print("  [textbook] no generation outputs yet (run --stage generate --execute first)")
        return
    print(f"  [textbook] {len(outputs)} generated rows across {outputs['model'].nunique()} models, "
          f"{outputs['strategy'].nunique()} strategies")
    if not execute:
        print(f"      would score the six-dimension reference-free rubric ({', '.join(RUBRIC)}) "
              f"1-5 with {JUDGE_MODEL} via src/evaluation/llm_judge_pipeline.py")
        if args.references:
            print(f"      and an optional reference-based check vs {args.references}")
        return
    items = outputs[["prompt_id", "query", "model", "strategy", "question"]].copy()
    items_path = EVAL_DIR / "textbook_judge_items.csv"
    items.to_csv(items_path, index=False)
    print(f"      wrote {items_path} ({len(items)} items) — feed to the reference-free judge:")
    print("      python src/evaluation/llm_judge_pipeline.py --input "
          f"{items_path} --mode reference_free --dimensions {','.join(RUBRIC)}")
    if args.references:
        refs = pd_pipe.load_references(args.references)
        sub = items[items["query"].isin(refs) | items["prompt_id"].isin(refs)].copy()
        if not sub.empty:
            key = sub["prompt_id"].where(sub["prompt_id"].isin(refs), sub["query"])
            scored = pd_pipe.score_items(sub["question"].tolist(), [refs[k] for k in key])
            for mkey in ("BLEU4", "ROUGEL", "METEOR", "ChrF", "BERTScore"):
                sub[mkey] = [r[mkey] for r in scored]
            path = EVAL_DIR / "textbook_reference_metrics.csv"
            sub.to_csv(path, index=False)
            print(f"      wrote reference-based check {path} ({len(sub)} rows)")


# ---------------------------------------------------------------- significance

def stage_significance(execute, args) -> None:
    """Friedman + paired Wilcoxon (Holm) over the judged rubric, plus the FIT-RAG paired delta.

    Reads the judged scores (results/pipeline/textbook_judge_scores.csv: one row per item with the six
    rubric columns, produced by the judge in the evaluate stage). Dry-run prints the plan.
    """
    from scipy import stats
    scores_path = EVAL_DIR / "textbook_judge_scores.csv"
    if not execute:
        print(f"  [textbook] would run Friedman across models/strategies and paired Wilcoxon (Holm) over "
              f"{', '.join(RUBRIC)}, plus the base-vs-FIT-RAG paired delta, on {scores_path.name}")
        return
    if not scores_path.exists():
        print(f"  [textbook] no {scores_path.name} yet (run the judge in the evaluate stage first)")
        return
    df = pd.read_csv(scores_path)
    out_rows = []
    for dim in RUBRIC:
        if dim not in df.columns:
            continue
        wide = df.pivot_table(index="query", columns="model", values=dim, aggfunc="mean").dropna()
        models = list(wide.columns)
        if len(models) >= 3 and len(wide) >= 3:
            fr = stats.friedmanchisquare(*[wide[m] for m in models])
            out_rows.append({"dim": dim, "test": "friedman", "stat": fr.statistic, "p": fr.pvalue, "n": len(wide)})
        pairs, pv = list(itertools.combinations(models, 2)), []
        for a, b in pairs:
            try:
                pv.append(stats.wilcoxon(wide[a], wide[b]).pvalue)
            except ValueError:
                pv.append(1.0)
        for (a, b), p, padj in zip(pairs, pv, pd_pipe.holm(pv)):
            out_rows.append({"dim": dim, "test": f"wilcoxon:{a}-{b}", "p": p, "p_holm": padj, "n": len(wide)})
    # FIT-RAG paired delta: base strategy vs its "+ FIT-RAG" counterpart on the same query.
    if "strategy" in df.columns:
        for base in sorted({s for s in df["strategy"].unique() if "FIT-RAG" not in s}):
            fit = f"{base} + FIT-RAG"
            if fit not in set(df["strategy"]):
                continue
            for dim in RUBRIC:
                if dim not in df.columns:
                    continue
                b = df[df["strategy"] == base].groupby("query")[dim].mean()
                f = df[df["strategy"] == fit].groupby("query")[dim].mean()
                common = b.index.intersection(f.index)
                if len(common) >= 3:
                    try:
                        p = stats.wilcoxon(b[common], f[common]).pvalue
                    except ValueError:
                        p = 1.0
                    out_rows.append({"dim": dim, "test": f"fitrag:{base}", "delta": float((f[common] - b[common]).mean()),
                                     "p": p, "n": len(common)})
    res = pd.DataFrame(out_rows)
    path = EVAL_DIR / "textbook_significance.csv"
    res.to_csv(path, index=False)
    print(f"  [textbook] wrote {path} ({len(res)} tests)")


# ----------------------------------------------------------------

STAGES = {"prompts": stage_prompts, "generate": stage_generate,
          "evaluate": stage_evaluate, "significance": stage_significance}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=list(STAGES) + ["all"], default="all")
    ap.add_argument("--models", nargs="+", choices=API_MODELS + LOCAL_MODELS, default=API_MODELS + LOCAL_MODELS)
    ap.add_argument("--references", help="CSV of (prompt_id-or-query, reference) for the optional reference-based check")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--execute", action="store_true", help="actually run (needs keys/GPU); default is a dry run")
    args = ap.parse_args(argv)
    args.local = []   # textbook locals always run as single-question; no hosted->local switch

    order = ["prompts", "generate", "evaluate", "significance"] if args.stage == "all" else [args.stage]
    print("AQG textbook pipeline" + ("  (EXECUTE)" if args.execute else "  (DRY RUN)"))
    print(f"  models : {', '.join(args.models)}   generation input: data/generation_prompts/textbook_prompts.csv only")
    print()
    for name in order:
        print(f"[{name}]")
        if name == "prompts":
            stage_prompts(args.execute)
        else:
            STAGES[name](args.execute, args)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

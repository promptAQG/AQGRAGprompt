#!/usr/bin/env python3
"""Efficiency analysis: token measurement, list-price API cost, and judging cost (R1.3 / R2.7).

One file for the whole efficiency analysis.

  * ``cost`` / ``by-dataset`` / ``judge`` read the *measured* per-sheet token counts that ship in
    ``results/*_token_summary.csv`` (and the judge logs in ``data/judge/``) and rebuild every
    efficiency/cost table in the paper. They do NOT need the source workbooks.
  * ``count`` is the raw measurement step: it re-tokenizes the prompts and outputs stored in the six
    generation workbooks (no generation, no paid API) and WRITES those ``*_token_summary.csv`` files,
    so the whole chain reproduces from the Zenodo-hosted workbooks. See docs/COST_AND_TOKENS.md.

Run from the repository root:

    python src/efficiency/efficiency.py all            # cost + by-dataset + judge (default; uses shipped counts)
    python src/efficiency/efficiency.py cost           # results/cost_by_model.csv, cost_by_strategy.csv, fitrag_savings.csv
    python src/efficiency/efficiency.py by-dataset      # results/efficiency_tokens_cost_by_model_dataset.csv
    python src/efficiency/efficiency.py judge           # GPT-5.5 judging token usage + cost estimate (prints)
    python src/efficiency/efficiency.py count           # re-measure tokens from the workbooks -> results/*_token_summary.csv
    AQG_WORKBOOKS=/path/to/workbooks python src/efficiency/efficiency.py count   # point at the Zenodo workbooks

PRICES ARE LIST PRICES (USD per 1M tokens), checked 2026-11-28 — replace with billed rates:
  GPT-4o  standard tier (openai)                  2.50 in / 10.00 out
  Gemini  gemini-3.1-flash-lite GA (ai.google.dev) 0.25 in /  1.50 out
  Llama   Fireworks serverless 4B-16B tier         0.20 in /  0.20 out  (run locally here -> no API cost)
"""
import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
JUDGE = ROOT / "data" / "judge"
PRICES = {"gpt4o": (2.50, 10.00), "gemini": (0.25, 1.50), "llama": (0.20, 0.20)}
HISTORY = "promptsHistory"
DATASETS = {"EduProbe LongPrompt": "EduProbe Long", "EduProbe ShortPrompt": "EduProbe Short",
            "EduProbe wop": "EduProbe wop", "KhanQ": "KhanQ", "Squaddev": "SQuAD dev"}

# ----- count (raw token measurement) config -----------------------------------------------------
# Measured Gemini/GPT-4o input-token ratio (CLAUDE.md note 1; 2026-11-27). Gemini input tokens are
# GPT-4o tokens x this ratio unless --gemini-api re-measures them with Google's count_tokens endpoint.
GEMINI_RATIO = 1.0469
GEMINI_MODEL = "gemini-3.1-flash-lite-preview"
COUNT_SKIP_SHEETS = {"evaluation_summary"}
# Tokenizer per model. T5-finetuned shares t5-large's vocab; flan_t5 uses flan-t5-large (both add </s>).
COUNT_TOKENIZERS = {"llama": ("unsloth/Meta-Llama-3.1-8B-Instruct", False),
                    "flan_t5": ("google/flan-t5-large", True), "t5_finetuned": ("t5-large", True)}
_QSPLIT = re.compile(r"_q\d+$")


# ----------------------------------------------------------------------------------------------
# cost  -  per-model / per-strategy cost and FIT-RAG savings  (was cost_table.py)
# ----------------------------------------------------------------------------------------------
def _strategy(sheet):
    s = sheet.lower()
    if "hybri" in s:
        return "Hybrid"
    if "rag" in s:
        return "RAG"
    shots = re.search(r"icl\D*?([357])", s)
    if shots:
        return f"ICL-{shots.group(1)}"
    return "Proposed" if "proposed" in s else "Simple"


def _load_tokens():
    """Input and output tokens per model, workbook, sheet and condition (from results/)."""
    read = lambda name: pd.read_csv(RES / name)
    gpt_in = read("input_token_summary.csv").query("model == 'gpt-4o'")
    inputs = pd.concat([gpt_in.assign(model="gpt4o"), read("llama_token_summary.csv").assign(model="llama"),
                        read("gemini_token_summary.csv").assign(model="gemini")])
    outputs = pd.concat([read("output_token_summary.csv").query("model in ['gpt4o', 'llama']"),
                         read("gemini_output_token_summary.csv").assign(model="gemini")])
    inputs["condition"] = [c.removeprefix("prompt_") if w.startswith(HISTORY) else ""
                           for w, c in zip(inputs.workbook, inputs.prompt_column)]
    outputs["condition"] = [re.sub(r"^\w+?_output_", "", g) if w.startswith(HISTORY) else ""
                            for w, g in zip(outputs.workbook, outputs.output_group)]
    keys = ["model", "workbook", "sheet", "condition"]
    inputs = inputs.groupby(keys, sort=False)[["prompts", "total_tokens"]].sum()
    outputs = outputs.groupby(keys, sort=False).agg(
        rows_with_output=("rows_with_output", "sum"), total_tokens=("total_tokens", "sum"),
        source=("output_source", "first"))
    table = inputs.join(outputs, lsuffix="_in", rsuffix="_out", how="outer").reset_index()
    assert table[["total_tokens_in", "total_tokens_out"]].notna().all().all(), "input/output rows do not match"
    return table


def _failed_gpt_input():
    """Input tokens of GPT-4o rows whose stored output is an API error.

    Recomputed from the per-row token files when they are present; otherwise the measured
    constant is used (the 37 MB per-row files are not shipped — see docs/COST_AND_TOKENS.md).
    """
    FALLBACK = 159_787  # measured 2026-11-28: 119 GPT-4o API-error rows (input_tokens_per_row.csv x output_tokens_per_row.csv)
    op, ip = RES / "output_tokens_per_row.csv", RES / "input_tokens_per_row.csv"
    if not (op.exists() and ip.exists()):
        return FALLBACK
    out = pd.read_csv(op).query("model == 'gpt4o' and has_error")
    inp = pd.read_csv(ip)
    on = ["workbook", "sheet", "excel_row"]
    return int(inp.merge(out[on].drop_duplicates(), on=on).gpt4o_tokens.sum())


def cost(quiet=False):
    t = _load_tokens()
    t["dataset"] = t.workbook.map(lambda w: next((v for k, v in DATASETS.items() if w.startswith(k)), "History"))
    t["strategy"] = t.sheet.map(_strategy)

    proposed = (t[t.strategy == "Proposed"].set_index(["model", "dataset"])
                .pipe(lambda p: p.total_tokens_out / p.rows_with_output))
    t["out_estimated_full"] = [
        r.rows_with_output * proposed[(r.model, r.dataset)] if r.source == "q_split" else r.total_tokens_out
        for r in t.itertuples()]

    rows = []
    failed = _failed_gpt_input()
    for model, (p_in, p_out) in PRICES.items():
        m = t[t.model == model]
        tokens_in = int(m.total_tokens_in.sum()) - (failed if model == "gpt4o" else 0)
        tokens_out = int(m.total_tokens_out.sum())
        cost_in, cost_out = tokens_in * p_in / 1e6, tokens_out * p_out / 1e6
        extra = (m.out_estimated_full.sum() - tokens_out) * p_out / 1e6
        rows.append({"model": model, "price_in": p_in, "price_out": p_out, "calls": int(m.rows_with_output.sum()),
                     "input_tokens": tokens_in, "output_tokens": tokens_out, "input_cost_usd": cost_in,
                     "output_cost_usd": cost_out, "total_usd": cost_in + cost_out,
                     "total_usd_with_estimated_rag_answers": cost_in + cost_out + extra,
                     "blended_usd_per_1M": (cost_in + cost_out) / (tokens_in + tokens_out) * 1e6})
    by_model = pd.DataFrame(rows)
    by_model["share_pct"] = by_model.total_usd / by_model.total_usd.sum() * 100
    by_model.round(3).to_csv(RES / "cost_by_model.csv", index=False)

    d = t[t.dataset != "History"].copy()
    d["mean_in"] = d.total_tokens_in / d.prompts
    d["mean_out"] = d.total_tokens_out / d.rows_with_output
    d["usd_per_1000"] = [(r.mean_in * PRICES[r.model][0] + r.mean_out * PRICES[r.model][1]) / 1000
                         for r in d.itertuples()]
    d["output_lower_bound"] = d.source.eq("q_split")
    d[["model", "dataset", "strategy", "mean_in", "mean_out", "usd_per_1000", "output_lower_bound"]] \
        .round(4).to_csv(RES / "cost_by_strategy.csv", index=False)

    h = t[t.dataset == "History"].set_index(["model", "condition"])
    saved = []
    for model, (p_in, p_out) in PRICES.items():
        for condition in [c for m, c in h.index if m == model and c.endswith("_fitrag")]:
            base, fit = h.loc[(model, condition.removesuffix("_fitrag"))], h.loc[(model, condition)]
            per_call = lambda r: (r.total_tokens_in / r.prompts * p_in
                                  + r.total_tokens_out / r.rows_with_output * p_out) / 1000
            saved.append({"model": model, "condition": condition.removesuffix("_fitrag"),
                          "mean_in_full": base.total_tokens_in / base.prompts,
                          "mean_in_fitrag": fit.total_tokens_in / fit.prompts,
                          "input_reduction_pct": 100 * (1 - fit.total_tokens_in / base.total_tokens_in),
                          "usd_per_1000_full": per_call(base), "usd_per_1000_fitrag": per_call(fit),
                          "cost_reduction_pct": 100 * (1 - per_call(fit) / per_call(base))})
    saved = pd.DataFrame(saved)
    saved.round(4).to_csv(RES / "fitrag_savings.csv", index=False)

    if not quiet:
        pd.set_option("display.width", 220)
        print(by_model.round(2).to_string(index=False))
        print(f"TOTAL ${by_model.total_usd.sum():.2f}  (with estimated RAG answers "
              f"${by_model.total_usd_with_estimated_rag_answers.sum():.2f}); failed GPT-4o input removed: {failed:,}")
        pivot = d.pivot_table(index=["model", "strategy"], columns="dataset", values="usd_per_1000", sort=False)
        print("\nUSD per 1,000 generations\n" + pivot.round(3).to_string())
        print("\nFIT-RAG, mean over conditions\n" + saved.groupby(["model"], sort=False)[
            ["input_reduction_pct", "cost_reduction_pct"]].agg(["min", "mean", "max"]).round(1).to_string())


# ----------------------------------------------------------------------------------------------
# by-dataset  -  token consumption + cost per model x dataset  (was build_efficiency_tables.py)
# ----------------------------------------------------------------------------------------------
def _dataset_of(wb):
    if "KhanQ" in wb:
        return "KhanQ"
    if "Squaddev" in wb:
        return "SQuAD-dev"
    if "promptsHistory" in wb:
        return "Textbook (history)"
    return "EduProbe"  # Long / Short / wop


def by_dataset(quiet=False):
    read = lambda name: pd.read_csv(RES / name)
    gpt_in = read("input_token_summary.csv")
    gpt_in = gpt_in[gpt_in.model == "gpt-4o"].copy()
    gpt_in["dataset"] = gpt_in.workbook.map(_dataset_of)
    gi = gpt_in.groupby("dataset").total_tokens.sum()
    gem_in = read("gemini_token_summary.csv"); gem_in["dataset"] = gem_in.workbook.map(_dataset_of)
    ei = gem_in.groupby("dataset").total_tokens.sum()
    lla_in = read("llama_token_summary.csv"); lla_in["dataset"] = lla_in.workbook.map(_dataset_of)
    li = lla_in.groupby("dataset").total_tokens.sum()
    out = read("output_token_summary.csv"); out["dataset"] = out.workbook.map(_dataset_of)
    go = out[out.model == "gpt4o"].groupby("dataset").total_tokens.sum()
    lo = out[out.model == "llama"].groupby("dataset").total_tokens.sum()
    gem_out = read("gemini_output_token_summary.csv"); gem_out["dataset"] = gem_out.workbook.map(_dataset_of)
    eo = gem_out.groupby("dataset").total_tokens.sum()

    # Paid APIs only. Llama ran locally from Hugging Face open weights -> no API cost.
    price = {"gpt4o": (2.5, 10.0), "gemini": (0.25, 1.5), "llama": (0.0, 0.0)}
    IN = {"gpt4o": gi, "gemini": ei, "llama": li}
    OUT = {"gpt4o": go, "gemini": eo, "llama": lo}
    datasets = ["EduProbe", "KhanQ", "SQuAD-dev", "Textbook (history)"]
    rows = []
    for m in ["gpt4o", "gemini", "llama"]:
        pin, pout = price[m]
        local = (pin == 0.0 and pout == 0.0)
        for dset in datasets:
            it = float(IN[m].get(dset, 0)); ot = float(OUT[m].get(dset, 0))
            rows.append(dict(model=m, dataset=dset, input_tokens=int(it), output_tokens=int(ot),
                             cost_usd=("local" if local else round(it / 1e6 * pin + ot / 1e6 * pout, 2))))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "efficiency_tokens_cost_by_model_dataset.csv", index=False)
    if not quiet:
        print(df.to_string(index=False))
        paid = df[df.cost_usd != "local"]
        print("\nPaid API total (GPT-4o + Gemini): USD", round(pd.to_numeric(paid.cost_usd).sum(), 2))


# ----------------------------------------------------------------------------------------------
# judge  -  GPT-5.5 LLM-as-judge token usage and cost estimate  (was judge_cost.py)
# ----------------------------------------------------------------------------------------------
def judge():
    logged = {
        "textbook (reduced)": JUDGE / "textbook_judge_scores.csv",
        "SQuAD (clean ICL)": JUDGE / "squad_judge_scores_all3_merged.csv",
        "KhanQ (proposed)": JUDGE / "khanq_proposed_judge_scores_merged.csv",
    }
    tot_in = tot_out = tot_n = 0
    print(f"{'campaign':22} {'calls':>6} {'in_tok':>10} {'out_tok':>9} {'mean_in':>8} {'mean_out':>8}")
    for name, f in logged.items():
        df = pd.read_csv(f)
        df = df[pd.to_numeric(df.in_tokens, errors="coerce").notna()]
        n = len(df); ti = df.in_tokens.astype(float).sum(); to = df.out_tokens.astype(float).sum()
        print(f"{name:22} {n:6d} {int(ti):10d} {int(to):9d} {ti / n:8.1f} {to / n:8.1f}")
        tot_in += ti; tot_out += to; tot_n += n
    mean_in, mean_out = tot_in / tot_n, tot_out / tot_n
    print(f"{'MEASURED TOTAL':22} {tot_n:6d} {int(tot_in):10d} {int(tot_out):9d} {mean_in:8.1f} {mean_out:8.1f}")

    bench = len(pd.read_csv(JUDGE / "judge_scores_combined_100_23k.csv"))
    grand_in = tot_in + bench * mean_in
    grand_out = tot_out + bench * mean_out
    print(f"\nBenchmark judging (token usage not logged): {bench} calls")
    print(f"GRAND judge calls: {tot_n + bench} | input ~{grand_in / 1e6:.1f}M | output ~{grand_out / 1e6:.1f}M")
    print("Billed OpenAI judging (textbook + re-judge) was metered; see docs/COST_AND_TOKENS.md.")


# ----------------------------------------------------------------------------------------------
# count  -  raw token measurement from the workbooks  (was count_tokens.py + count_output_tokens.py)
# ----------------------------------------------------------------------------------------------
def _clean(x):
    """Workbook cell text -> str; drops the OOXML '_x000D_' escape, '' for blanks (as in the counts)."""
    s = str(x).strip()
    return "" if s.lower() == "nan" else s.replace("_x000D_", "")


def _iter_sheets(path):
    xl = pd.ExcelFile(path)
    for sn in xl.sheet_names:
        if sn in COUNT_SKIP_SHEETS:
            continue
        df = xl.parse(sn)
        df.columns = [str(c) for c in df.columns]
        yield sn, df


def _prompt_cols(df):
    """Prompt column(s) by name: contain 'prompt', not 'output'/'__', median length >= 50 chars
    (drops the short 'Long Prompt'/'Short Prompt' seeds). Falls back to the first column."""
    cand = [c for c in df.columns if "prompt" in c.lower() and "output" not in c.lower() and "__" not in c]
    cand = [c for c in cand if pd.Series([len(_clean(v)) for v in df[c].tolist()]).median() >= 50]
    return cand or [df.columns[0]]


def _output_cols(df, frag):
    """Output column(s) for one model + which tier matched: raw | q_split | squad_q | none.
    Never collects a raw '{m}_output' together with its '_qN' splits (would double-count)."""
    cols = [c for c in df.columns if "__" not in c]
    base = rf"{re.escape(frag)}(?:_large)?_output"
    raw = [c for c in cols if re.fullmatch(rf"{base}(?:_\w+)?", c) and not _QSPLIT.search(c)]
    if raw:
        return raw, "raw"
    split = [c for c in cols if re.fullmatch(rf"{base}(?:_\w+)?_q\d+", c)]
    if split:
        return split, "q_split"
    squad = [c for c in cols if re.fullmatch(rf"{re.escape(frag)}_q\d+", c)]
    return (squad, "squad_q") if squad else ([], "none")


def _count_tokenizers():
    """{model: fn(list[str]) -> list[int]} for every locally tokenizable model (no API)."""
    import tiktoken
    from transformers import AutoTokenizer
    enc = tiktoken.get_encoding("o200k_base")   # GPT-4o

    def batched(fn):
        def run(texts):
            out = []
            for i in range(0, len(texts), 1000):
                out += fn(texts[i:i + 1000])
            return out
        return run

    toks = {"gpt4o": batched(lambda b: [len(x) for x in enc.encode_ordinary_batch(b)])}
    for model, (repo, special) in COUNT_TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(repo)
        toks[model] = batched(lambda b, t=tok, s=special:
                              [len(ids) for ids in t(b, add_special_tokens=s, verbose=False)["input_ids"]])
    return toks


def count(data_dir=None, gemini_ratio=GEMINI_RATIO, gemini_api=False, quiet=False):
    import numpy as np
    data = Path(data_dir or os.environ.get("AQG_WORKBOOKS") or ROOT / "workbooks")
    paths = sorted(p for p in data.glob("*.xls*") if not p.name.startswith("~$"))
    if not paths:
        sys.exit(f"No workbooks in {data.resolve()} (set AQG_WORKBOOKS or --data-dir; see docs/DATA_AVAILABILITY.md).")
    print("Workbooks:", [p.name for p in paths])
    toks = _count_tokenizers()

    in_rows, llama_rows, gem_rows, in_per_row = [], [], [], []   # input side
    cells = []                                                    # one record per stored output cell
    for path in paths:
        print("Reading", path.name, flush=True)
        for sn, df in _iter_sheets(path):
            # ---- input tokens (one row per prompt column) ----
            for col in _prompt_cols(df):
                texts = [p for v in df[col].tolist() if (p := _clean(v))]
                if not texts:
                    continue
                g, lla = toks["gpt4o"](texts), toks["llama"](texts)
                ga = np.asarray(g)
                in_rows.append({"model": "gpt-4o", "workbook": path.name, "sheet": sn, "prompt_column": col,
                                "prompts": len(g), "mean_tokens": round(float(ga.mean()), 1),
                                "median_tokens": float(np.median(ga)), "min_tokens": int(ga.min()),
                                "max_tokens": int(ga.max()), "total_tokens": int(ga.sum()),
                                "unique_prompts": len(set(texts)),
                                "total_tokens_unique": int(sum(toks["gpt4o"](list(dict.fromkeys(texts))))),
                                "pct_over_512": round(100 * float((ga > 512).mean()), 2)})
                la = np.asarray(lla)
                llama_rows.append({"workbook": path.name, "sheet": sn, "prompt_column": col, "prompts": len(lla),
                                   "mean_tokens": round(float(la.mean()), 1), "median_tokens": float(np.median(la)),
                                   "min_tokens": int(la.min()), "max_tokens": int(la.max()),
                                   "total_tokens": int(la.sum())})
                gem_tot = round(int(ga.sum()) * gemini_ratio)
                gem_rows.append({"workbook": path.name, "sheet": sn, "prompt_column": col,
                                 "gemini_model": GEMINI_MODEL, "prompts": len(g), "total_tokens": gem_tot,
                                 "mean_tokens": round(gem_tot / len(g), 1), "gpt4o_total": int(ga.sum()),
                                 "gemini_to_gpt4o": gemini_ratio})
                for excel_row, n in enumerate(g, start=2):
                    in_per_row.append((path.name, sn, excel_row, n))
            # ---- output cells (gpt4o/llama/T5 counted locally; gemini exported for the API) ----
            for model in ["gpt4o", "llama", "flan_t5", "t5_finetuned", "gemini"]:
                ocols, source = _output_cols(df, model)
                for col in ocols:
                    group = "q1..qN" if source != "raw" else col
                    for excel_row, value in enumerate(df[col].tolist(), start=2):
                        text = _clean(value)
                        status = "empty" if not text else "error" if text.startswith("ERROR") else "ok"
                        cells.append((path.name, sn, model, group, source, col, excel_row, status,
                                      text if status == "ok" else ""))

    cells = pd.DataFrame(cells, columns=["workbook", "sheet", "model", "output_group", "output_source",
                                         "column", "excel_row", "status", "text"])
    cells["tokens"] = 0
    for model in ["gpt4o", "llama", "flan_t5", "t5_finetuned"]:
        mask = (cells.model == model) & (cells.status == "ok")
        cells.loc[mask, "tokens"] = toks[model](cells.loc[mask, "text"].tolist())

    keys = ["workbook", "sheet", "model", "output_group", "output_source"]
    per_call = (cells.assign(ok=cells.status.eq("ok"), error=cells.status.eq("error"))
                .groupby(keys + ["excel_row"], sort=False)[["tokens", "ok", "error"]].sum().reset_index())
    per_call["has_output"] = per_call.ok > 0
    per_call["has_error"] = per_call.error > 0
    per_call["no_output"] = ~per_call.has_output & ~per_call.has_error
    summary = (per_call.groupby(keys, sort=False)
               .agg(rows=("excel_row", "size"), rows_with_output=("has_output", "sum"),
                    rows_error=("has_error", "sum"), rows_empty=("no_output", "sum"),
                    total_tokens=("tokens", "sum"), max_tokens=("tokens", "max")).reset_index())
    summary["mean_tokens"] = (summary.total_tokens / summary.rows_with_output.where(
        summary.rows_with_output > 0)).round(1)

    RES.mkdir(exist_ok=True)
    pd.DataFrame(in_rows).to_csv(RES / "input_token_summary.csv", index=False)
    pd.DataFrame(llama_rows).to_csv(RES / "llama_token_summary.csv", index=False)
    pd.DataFrame(gem_rows).to_csv(RES / "gemini_token_summary.csv", index=False)
    pd.DataFrame(in_per_row, columns=["workbook", "sheet", "excel_row", "gpt4o_tokens"]).to_csv(
        RES / "input_tokens_per_row.csv", index=False)
    local = summary[summary.model != "gemini"]
    local.to_csv(RES / "output_token_summary.csv", index=False)
    (per_call[per_call.model != "gemini"][keys + ["excel_row", "tokens", "has_output", "has_error"]]
     .to_csv(RES / "output_tokens_per_row.csv", index=False))
    gemini_cells = cells[(cells.model == "gemini") & (cells.status == "ok")]
    gemini_cells[keys + ["column", "excel_row", "text"]].to_csv(RES / "gemini_outputs.csv.gz", index=False)

    if gemini_api:
        _count_gemini_outputs(gemini_cells, keys)

    if not quiet:
        print("\n--- input tokens (per model totals) ---")
        print(f"  gpt-4o  {sum(r['total_tokens'] for r in in_rows):>12,}")
        print(f"  gemini  {sum(r['total_tokens'] for r in gem_rows):>12,}  (gpt-4o x {gemini_ratio})")
        print(f"  llama   {sum(r['total_tokens'] for r in llama_rows):>12,}")
        print("\n--- output tokens (per model, local) ---")
        print(local.groupby("model", sort=False).total_tokens.sum().astype(int).to_string())
        print(f"\nGemini output cells exported for the API step: {len(gemini_cells):,}"
              + ("" if gemini_api else "  (run with --gemini-api, or the Colab cell, to count them)"))
        print(f"\nWrote results/input_token_summary.csv, llama_token_summary.csv, gemini_token_summary.csv,")
        print("      output_token_summary.csv, {input,output}_tokens_per_row.csv, gemini_outputs.csv.gz")
        print("Then: python src/efficiency/efficiency.py cost   (rebuilds the cost tables from these counts).")


def _count_gemini_outputs(gemini_cells, keys, chunk_chars=1_000_000):
    """Count the exported Gemini output text with Google's free count_tokens endpoint (needs GEMINI_API_KEY).
    Writes results/gemini_output_token_summary.csv. Mirrors count_gemini_outputs_colab.py."""
    try:
        from google import genai
    except ImportError:
        sys.exit("--gemini-api needs google-genai:  pip install google-genai  (and GEMINI_API_KEY set).")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    rows = []
    for key, group in gemini_cells.groupby(keys, sort=False):
        chunks, cur, size = [], [], 0
        for text in group["text"].astype(str):
            if cur and size + len(text) > chunk_chars:
                chunks.append(cur); cur, size = [], 0
            cur.append(text); size += len(text)
        chunks.append(cur)
        total = sum(client.models.count_tokens(model=GEMINI_MODEL, contents=c).total_tokens for c in chunks)
        n = group.excel_row.nunique()
        rows.append(dict(zip(keys, key), gemini_model=GEMINI_MODEL, rows_with_output=n,
                         total_tokens=total, mean_tokens=round(total / n, 1)))
        pd.DataFrame(rows).to_csv(RES / "gemini_output_token_summary.csv", index=False)
    print(f"Gemini output tokens: {sum(r['total_tokens'] for r in rows):,} -> results/gemini_output_token_summary.csv")


def main():
    ap = argparse.ArgumentParser(description="Efficiency: tokens, cost, judging cost (R1.3 / R2.7).")
    ap.add_argument("task", nargs="?", default="all",
                    choices=["all", "cost", "by-dataset", "judge", "count"], help="which analysis to run")
    ap.add_argument("--data-dir", default=None, help="folder with the workbooks (count; else $AQG_WORKBOOKS or ./workbooks)")
    ap.add_argument("--gemini-ratio", type=float, default=GEMINI_RATIO, help="Gemini/GPT-4o input-token ratio (count)")
    ap.add_argument("--gemini-api", action="store_true", help="also count Gemini OUTPUT tokens via the API (count)")
    a = ap.parse_args()
    task = a.task
    if task == "count":
        count(data_dir=a.data_dir, gemini_ratio=a.gemini_ratio, gemini_api=a.gemini_api)
        return
    if task in ("all", "cost"):
        cost()
    if task in ("all", "by-dataset"):
        print("\n" + "=" * 70 + "\nToken consumption and cost by model x dataset\n" + "=" * 70)
        by_dataset()
    if task in ("all", "judge"):
        print("\n" + "=" * 70 + "\nLLM-as-judge cost\n" + "=" * 70)
        judge()


if __name__ == "__main__":
    main()

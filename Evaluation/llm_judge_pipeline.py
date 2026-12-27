"""
llm_judge_pipeline.py
=====================================================================
LLM-as-a-Judge pipeline for educational Question-Generation evaluation.
Adapted for Azure OpenAI (gpt-5.5-1) and the RAGAS_input_by_dataset.xlsx
multi-sheet format used in this study.

WHAT IT DOES
  1. Reads one sheet from RAGAS_input_by_dataset.xlsx (or any flat CSV/XLSX).
  2. Stratified-samples N rows per (model × prompt_type) cell, qa1 only,
     skipping skip_no_answer rows.
  3. Sends each item to gpt-5.5-1 with a fixed anchored rubric, requesting
     JSON scores on: grammaticality, relevance, complexity, answerability,
     faithfulness, usefulness.
  4. Branches ANSWERABILITY definition by dataset:
       - SQuAD  -> extractive  (span must exist in passage)
       - KhanQ / EduProbe -> supported/inferential
  5. Saves a resumable scored CSV, preserving model + prompt_type for analysis.
  6. If a human-scores file is provided, computes per-dimension Spearman / Pearson /
     Kendall correlation (human vs judge) for MIRROR-style validation.

USAGE
    # Test run: 5 items from EduProbe_long sheet
    python llm_judge_pipeline.py --sheet EduProbe_long --limit 5

    # Full stratified run: 30 items per (model × prompt_type) cell
    python llm_judge_pipeline.py --sheet EduProbe_long --sample-n 30

    # After collecting human annotations, validate the judge
    python llm_judge_pipeline.py --sheet EduProbe_long --correlate-only \
        --human human_scores.xlsx

    # Different input file
    python llm_judge_pipeline.py --input /path/to/questions.csv --dataset khanq

REQUIRED
    pip install openai pandas openpyxl scipy numpy tqdm
=====================================================================
"""

import os, re, json, time, argparse, warnings
import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore", category=UserWarning)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_INPUT   = "/path/to/Downloads/RAGAS_input_by_dataset.xlsx"
OUTPUT_DIR      = "/path/to/SS Eval/llm_judge_results"

# Azure endpoint from codex/config.toml
AZURE_BASE_URL  = "https://YOUR-RESOURCE.openai.azure.com/openai/v1"
MODEL           = "gpt-5.5-1"

MAX_RETRIES     = 4
RETRY_BACKOFF   = 2.0          # seconds, doubled each retry
CONCURRENCY     = 25           # parallel API calls
PARTIAL_SAVE_EVERY = 50        # flush to disk every N completed rows

# Columns in the input file (these match RAGAS_input_by_dataset.xlsx exactly)
COL_DATASET    = "dataset"
COL_PROMPT     = "strategy"       # strategy label — "strategy" in TAC-built input,
                                  # falls back to "prompt_type" in RAGAS input
COL_MODEL      = "model"
COL_QA_INDEX   = "qa_index"
COL_CONTEXT    = "context"        # "context" in TAC-built input; also accepts "contexts"
COL_QUESTION   = "question"
COL_EVAL_SCOPE = "eval_scope"

DIMENSIONS = ["grammaticality", "relevance", "complexity",
              "answerability", "faithfulness", "usefulness"]

# ─────────────────────────────────────────────────────────────────────────────
# 1. RUBRIC  (system prompt, cached prefix)
# ─────────────────────────────────────────────────────────────────────────────
RUBRIC_SYSTEM = """You are an expert evaluator of automatically generated educational questions.
Rate ONE generated question on six dimensions using INTEGER scores 1–5 (1=worst, 5=best).
Judge ONLY the generated question against the supplied passage (and prompt strategy label, if given).

GRAMMATICALITY — grammatical/syntactic correctness of the question as a standalone sentence.
  1 severe errors, hard to read | 2 several errors | 3 minor errors |
  4 nearly perfect | 5 fully correct.

RELEVANCE — pertains to the key concepts of the passage / prompting context.
  1 unrelated | 2 weakly related | 3 partially on-topic |
  4 clearly on-topic | 5 directly targets the central concepts.

COMPLEXITY — reasoning demand, Bloom's revised taxonomy.
  1 trivial recall of one explicit fact | 2 simple recall/paraphrase |
  3 understanding/combining two passage elements | 4 application or analysis |
  5 evaluation, synthesis, or genuine higher-order reasoning.

ANSWERABILITY — see the dataset-specific rule in the user message.
  1 not answerable | 2 only weakly addressable | 3 partially answerable |
  4 answerable | 5 fully answerable.

FAITHFULNESS / GROUNDEDNESS — does the question stay within the passage?
  1 introduces entities/claims absent from the passage (hallucination) |
  2 largely relies on outside knowledge |
  3 mostly grounded, one minor unsupported presupposition |
  4 grounded, negligible outside framing |
  5 fully grounded; every presupposition is supported by the passage.

USEFULNESS — would a teacher include this in a real assessment for the target level?
  1 not usable | 2 poor | 3 acceptable with edits | 4 good | 5 ready to use.

Return ONLY a JSON object, no prose, no markdown fences:
{"grammaticality": X, "relevance": X, "complexity": X, "answerability": X, "faithfulness": X, "usefulness": X}"""

ANSWERABILITY_RULE = {
    "squad":     ("EXTRACTIVE answerability: the question is answerable ONLY if its answer "
                  "is a text span directly extractable from the passage."),
    "khanq":     ("SUPPORTED/INFERENTIAL answerability: the question is answerable if a student "
                  "could reasonably respond using the logic and information of the passage, "
                  "even if no exact span exists."),
    "eduprobe":  ("SUPPORTED/INFERENTIAL answerability: the question is answerable if a student "
                  "could reasonably respond using the logic and information of the passage, "
                  "even if no exact span exists."),
}


def build_user_message(dataset: str, context: str, prompt_strategy: str, question: str) -> str:
    ds = (dataset or "").strip().lower()
    rule = ANSWERABILITY_RULE.get(ds, ANSWERABILITY_RULE["eduprobe"])
    strat_block = (f"\nPROMPT STRATEGY: {prompt_strategy}\n"
                   if prompt_strategy and str(prompt_strategy).strip() else "")
    return (f"DATASET ANSWERABILITY RULE: {rule}\n"
            f"\nPASSAGE:\n{context}\n"
            f"{strat_block}"
            f"\nGENERATED QUESTION:\n{question}\n"
            f"\nReturn the JSON scores now.")


# ─────────────────────────────────────────────────────────────────────────────
# 2. API CLIENT  (Azure, same endpoint used by Ragas pipeline)
# ─────────────────────────────────────────────────────────────────────────────
def get_client():
    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "AZURE_OPENAI_API_KEY not set. It should already be in your terminal env.")
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=AZURE_BASE_URL)


def call_judge(client, user_msg: str) -> str:
    """Call the judge model; handles reasoning-model quirks and retries."""
    kwargs = dict(
        model=MODEL,
        messages=[
            {"role": "system", "content": RUBRIC_SYSTEM},
            {"role": "user",   "content": user_msg},
        ],
        response_format={"type": "json_object"},
    )
    # gpt-5.5-1 uses max_completion_tokens; try temperature first, drop if rejected
    try_temp = True
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if try_temp:
                kwargs["temperature"] = 0
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content
        except Exception as e:
            msg = str(e).lower()
            if "temperature" in msg and try_temp:
                kwargs.pop("temperature", None)
                try_temp = False
                continue
            if "max_tokens" in msg:
                kwargs.pop("max_tokens", None)
                kwargs["max_completion_tokens"] = 512
                continue
            if attempt == MAX_RETRIES:
                raise
            # rate-limit (429) → wait longer
            wait = RETRY_BACKOFF * (2 ** (attempt - 1))
            if "429" in msg or "rate" in msg or "limit" in msg:
                wait = max(wait, 10)
            time.sleep(wait)
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# 3. PARSE + VALIDATE JSON
# ─────────────────────────────────────────────────────────────────────────────
def parse_scores(raw: str) -> dict:
    out = {d: np.nan for d in DIMENSIONS}
    if not raw:
        return out
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return out
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return out
    for d in DIMENSIONS:
        v = data.get(d)
        try:
            iv = int(round(float(v)))
            if 1 <= iv <= 5:
                out[d] = iv
        except (TypeError, ValueError):
            pass
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 4a. BUILD JUDGE INPUT FROM EVAL XL FILES
# ─────────────────────────────────────────────────────────────────────────────
EVAL_XL_DIR = "/path/to/SS Eval/eval xl"

# Maps eval xl file → (dataset_label, passage_variant)
EVAL_XL_SOURCES = {
    "EduProbe LongPrompt GeneratedQuestions.xlsx":  ("EduProbe", "long"),
    "EduProbe ShortPrompt GeneratedQuestions.xlsx": ("EduProbe", "short"),
    "EduProbe wop GeneratedQuestions.xlsx":         ("EduProbe", "wop"),
    "KhanQ GeneratedQuestions.xlsx":                ("KhanQ",    "khanq"),
    "Squaddev GeneratedQuestions.xlsx":             ("SQuAD",    "squad"),
}

# Context column candidates (first found wins)
_CTX_COLS = ["Context", "context", "passage"]
# Reference question column candidates
_REF_COLS = ["ground truth Question", "groudTruthQuestion", "reference_question"]

# Per-model q1 column patterns (tries left to right, uses first found)
_MODEL_Q1 = {
    "gemini":      ["gemini_output_q1", "gemini_output_3shot_q1", "gemini_q1"],
    "gpt4o":       ["gpt4o_output_q1",  "gpt4o_output_3shot_q1",  "gpt4o_q1"],
    "llama":       ["llama_output_q1",  "llama_output_3shot_q1",  "llama_q1"],
    "flan_t5":     ["flan_t5_output_q1", "flan_t5_large_output_q1",
                    "flan_t5_question",  "flan_t5_large_question"],
    "t5_finetuned": ["t5_finetuned_output_q1", "t5_finetuned_output_3shot_q1",
                     "t5_finetuned_question"],
}

# SQuAD all-q patterns (q1–q5 for big models; 1 q for small models)
_SQUAD_ALL_Q = {
    "gemini":      [f"gemini_q{i}" for i in range(1, 6)],
    "gpt4o":       [f"gpt4o_q{i}"  for i in range(1, 6)],
    "llama":       [f"llama_q{i}"  for i in range(1, 6)],
    "flan_t5":     ["flan_t5_question", "flan_t5_large_question"],
    "t5_finetuned": ["t5_finetuned_question"],
}


def _find_col(df_cols, candidates):
    return next((c for c in candidates if c in df_cols), None)


def _extract_sheet(df: pd.DataFrame, sheet_name: str,
                   dataset_label: str, passage_variant: str,
                   squad_all_q: bool = False) -> pd.DataFrame:
    """
    Unpivot one wide-format sheet into tall format rows.
    Each row = one (context, reference_question, strategy, model, qa_index, question).
    """
    ctx_col = _find_col(df.columns, _CTX_COLS)
    if ctx_col is None:
        print(f"    [{sheet_name}] no context column — skipping")
        return pd.DataFrame()
    ref_col = _find_col(df.columns, _REF_COLS)

    rows = []
    is_squad = dataset_label == "SQuAD"
    model_q_map = _SQUAD_ALL_Q if (is_squad and squad_all_q) else _MODEL_Q1

    for model_name, q_candidates in model_q_map.items():
        # collect valid question columns present in this sheet
        q_cols = [c for c in q_candidates if c in df.columns]
        if not q_cols:
            continue
        for qi, qcol in enumerate(q_cols, start=1):
            sub = df[[ctx_col]
                      + ([ref_col] if ref_col else [])
                      + [qcol]].copy()
            sub.columns = (["context", "reference_question", "question"]
                           if ref_col else ["context", "question"])
            if ref_col is None:
                sub["reference_question"] = ""
            sub = sub[sub["question"].notna() &
                      (sub["question"].astype(str).str.strip() != "") &
                      (sub["question"].astype(str).str.strip() != "nan")]
            sub["dataset"]         = dataset_label
            sub["passage_variant"] = passage_variant
            sub["strategy"]        = sheet_name
            sub["model"]           = model_name
            sub["qa_index"]        = f"q{qi}"
            rows.append(sub)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def build_judge_input(eval_xl_dir: str = EVAL_XL_DIR,
                      out_path: str = None,
                      sample_n: int = 30,
                      squad_all_q: bool = True,
                      seed: int = 42,
                      exclude_path: str = None) -> str:
    """
    Build a flat judge-input CSV from the eval xl files.
    Each row = one (dataset, passage_variant, strategy, model, qa_index, context,
                    reference_question, question).
    Stratified sample of sample_n rows per (strategy × model × qa_index) cell,
    EXCEPT SQuAD all-q: sample_n per (strategy × model) then unpack all questions.

    exclude_path: path to an existing judge input CSV whose rows should NOT be re-sampled.
                  Rows are excluded by matching (dataset, strategy, model, qa_index, context).
    """
    if out_path is None:
        out_path = os.path.join(OUTPUT_DIR, "judge_input_from_evalxl.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Build exclusion set: frozenset of (dataset, strategy, model, qa_index, ctx_norm) tuples
    excl_set = set()
    if exclude_path and os.path.exists(exclude_path):
        excl_df = pd.read_csv(exclude_path)
        for _, row in excl_df.iterrows():
            key = (
                str(row.get("dataset", "")).strip(),
                str(row.get("strategy", "")).strip(),
                str(row.get("model", "")).strip(),
                str(row.get("qa_index", "")).strip(),
                str(row.get("context", "")).strip()[:500],   # truncate for matching
            )
            excl_set.add(key)
        print(f"  Exclusion set loaded: {len(excl_set)} previously-sampled rows from {exclude_path}")

    def _filter_seen(sheet_rows: pd.DataFrame) -> pd.DataFrame:
        """Remove rows whose (dataset, strategy, model, qa_index, context) are in excl_set."""
        if not excl_set:
            return sheet_rows
        mask = sheet_rows.apply(
            lambda r: (
                str(r.get("dataset", "")).strip(),
                str(r.get("strategy", "")).strip(),
                str(r.get("model", "")).strip(),
                str(r.get("qa_index", "")).strip(),
                str(r.get("context", "")).strip()[:500],
            ) not in excl_set,
            axis=1,
        )
        return sheet_rows[mask]

    chunks = []
    for fname, (dataset_label, passage_variant) in EVAL_XL_SOURCES.items():
        fpath = os.path.join(eval_xl_dir, fname)
        if not os.path.exists(fpath):
            print(f"  WARNING: {fname} not found — skipping.")
            continue
        print(f"  Loading {fname} …")
        xl = pd.read_excel(fpath, sheet_name=None)
        print(f"    Sheets: {list(xl.keys())}")

        for sheet_name, df in xl.items():
            is_squad = dataset_label == "SQuAD"
            use_all_q = squad_all_q and is_squad

            if use_all_q:
                # For SQuAD all-q: identify already-seen passage contexts per strategy,
                # remove them, then sample from remaining passages.
                ctx_col = _find_col(df.columns, _CTX_COLS)
                if ctx_col is None:
                    continue
                if excl_set:
                    # find contexts already seen for this dataset+sheet (any model)
                    seen_ctx = {k[4] for k in excl_set
                                if k[0] == dataset_label and k[1] == sheet_name}
                    df = df[~df[ctx_col].astype(str).str.strip().str[:500].isin(seen_ctx)]
                df_sample = df.sample(min(sample_n, len(df)), random_state=seed)
                sheet_rows = _extract_sheet(df_sample, sheet_name,
                                            dataset_label, passage_variant,
                                            squad_all_q=True)
            else:
                # Extract all rows first, filter seen, then stratified-sample per (model × qa_index)
                sheet_rows = _extract_sheet(df, sheet_name,
                                            dataset_label, passage_variant,
                                            squad_all_q=False)
                if len(sheet_rows) == 0:
                    continue
                sheet_rows = _filter_seen(sheet_rows)
                if len(sheet_rows) == 0:
                    print(f"    [{sheet_name}] all rows already sampled — skipping")
                    continue
                if sample_n > 0:
                    sampled = []
                    for _, grp in sheet_rows.groupby(["model", "qa_index"], sort=False):
                        sampled.append(grp.sample(min(sample_n, len(grp)),
                                                  random_state=seed))
                    sheet_rows = pd.concat(sampled, ignore_index=True)

            if len(sheet_rows):
                chunks.append(sheet_rows)
                print(f"    [{sheet_name}] {len(sheet_rows)} rows")

    if not chunks:
        raise RuntimeError("No data extracted. Check EVAL_XL_DIR path.")

    full = pd.concat(chunks, ignore_index=True)
    full = full.dropna(subset=["context", "question"])
    full.to_csv(out_path, index=False)

    print(f"\nBuilt judge input: {len(full)} rows → {out_path}")
    coarse = full.groupby(["dataset", "passage_variant",
                            "strategy", "model"]).size().reset_index(name="n")
    print(coarse.to_string(index=False))
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# 4. LOAD + STRATIFIED SAMPLE
# ─────────────────────────────────────────────────────────────────────────────
def load_sheet(input_path: str, sheet: str = None) -> pd.DataFrame:
    path = input_path.lower()
    if path.endswith(".csv"):
        return pd.read_csv(input_path)
    xl = pd.read_excel(input_path, sheet_name=None)
    if sheet:
        if sheet not in xl:
            avail = list(xl.keys())
            raise ValueError(f"Sheet '{sheet}' not found. Available: {avail}")
        return xl[sheet]
    if len(xl) == 1:
        return list(xl.values())[0]
    raise ValueError(f"Multi-sheet file — specify --sheet. Available: {list(xl.keys())}")


def stratified_sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """
    Sample N rows per (model × prompt_type) cell.
    Only qa1 rows, only rows where eval_scope != 'skip_no_answer'.
    Uses an explicit concat loop so all columns (including group cols) are preserved.
    """
    mask = pd.Series([True] * len(df), index=df.index)
    if COL_EVAL_SCOPE in df.columns:
        mask &= df[COL_EVAL_SCOPE] != "skip_no_answer"
    if COL_QA_INDEX in df.columns:
        # accept qa1/q1 (EduProbe/KhanQ) and q1-q5 (SQuAD all-q)
        mask &= df[COL_QA_INDEX].astype(str).str.strip().str.match(r"^q[a]?\d+$")
    df = df[mask].copy()

    group_cols = [c for c in [COL_MODEL, "strategy", "prompt_type"] if c in df.columns]
    if not group_cols:
        return df.sample(min(n, len(df)), random_state=seed).reset_index(drop=True)

    chunks = []
    for _, group in df.groupby(group_cols, sort=False):
        chunks.append(group.sample(min(n, len(group)), random_state=seed))
    return pd.concat(chunks, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# 5. SCORE FILE  (concurrent, resumable)
# ─────────────────────────────────────────────────────────────────────────────
def score_file(df: pd.DataFrame, out_path: str) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # resolve flexible column names
    # context column: "context" (TAC-built) or "contexts" (RAGAS input)
    ctx_col = next((c for c in ["context", "contexts", "Context", "Passage"]
                    if c in df.columns), None)
    if ctx_col is None:
        raise ValueError(f"No context column found. Columns: {df.columns.tolist()}")
    q_col = next((c for c in ["question", "Question", "GeneratedQuestion"]
                  if c in df.columns), None)
    if q_col is None:
        raise ValueError(f"No question column found. Columns: {df.columns.tolist()}")
    # prompt/strategy: "strategy" (TAC-built) or "prompt_type" (RAGAS input)
    strat_col = next((c for c in ["strategy", "prompt_type", "Prompt", "prompt"]
                      if c in df.columns), None)

    # assign stable item_ids
    df = df.copy().reset_index(drop=True)
    df["_item_id"] = df.index.astype(str)

    # resume: load already-scored ids
    done = set()
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path, dtype={"item_id": str})
        done = set(prev["item_id"].tolist())
        print(f"Resuming: {len(done)} items already scored.")

    pending = df[~df["_item_id"].isin(done)].copy()
    if pending.empty:
        print("All items already scored.")
        return out_path

    client = get_client()
    write_header = not os.path.exists(out_path)
    extra_cols = [c for c in [COL_DATASET, COL_MODEL, "strategy", "prompt_type",
                               "passage_variant", COL_QA_INDEX]
                  if c in df.columns]

    results_buffer = []

    def score_row(row):
        dataset   = str(row.get(COL_DATASET, "")).strip().lower()
        context   = str(row.get(ctx_col, row.get("contexts", "")))
        strategy  = str(row.get(strat_col, "")) if strat_col else ""
        question  = str(row.get(q_col, ""))
        user_msg  = build_user_message(dataset, context, strategy, question)
        try:
            raw = call_judge(client, user_msg)
        except Exception as e:
            print(f"  [item {row['_item_id']}] API error: {e}")
            raw = ""
        scores = parse_scores(raw)
        return row["_item_id"], row, scores, raw

    with open(out_path, "a", encoding="utf-8", newline="") as fh:
        if write_header:
            extra_header = ",".join(extra_cols)
            if extra_header:
                extra_header += ","
            fh.write(f"item_id,{extra_header}" + ",".join(DIMENSIONS) + ",raw_reply\n")

        rows_list = [row for _, row in pending.iterrows()]
        completed = 0

        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            futures = {pool.submit(score_row, row): row for row in rows_list}
            pbar = tqdm(total=len(futures), desc="Scoring", unit="item")

            for fut in as_completed(futures):
                iid, row, scores, raw = fut.result()
                extra_vals = ",".join(str(row.get(c, "")) for c in extra_cols)
                if extra_vals:
                    extra_vals += ","
                dim_vals = ",".join(
                    ("" if pd.isna(scores[d]) else str(scores[d])) for d in DIMENSIONS)
                safe_raw = raw.replace('"', "'").replace("\n", " ")[:300]
                fh.write(f'"{iid}",{extra_vals}{dim_vals},"{safe_raw}"\n')

                completed += 1
                if completed % PARTIAL_SAVE_EVERY == 0:
                    fh.flush()
                pbar.update(1)
            pbar.close()

    print(f"\nSaved judge scores -> {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# 6. HUMAN vs JUDGE CORRELATION
# ─────────────────────────────────────────────────────────────────────────────
def correlate(judge_path: str, human_path: str) -> str:
    judge = pd.read_csv(judge_path, dtype={"item_id": str})
    human = (pd.read_csv(human_path) if human_path.lower().endswith(".csv")
             else pd.read_excel(human_path))
    if "item_id" not in human.columns:
        raise ValueError("Human scores file must have an 'item_id' column "
                         "matching the item_id values in the judge scores CSV.")
    human["item_id"] = human["item_id"].astype(str)

    rows = []
    for d in DIMENSIONS:
        if d not in human.columns:
            print(f"  (human file has no '{d}' column — skipped)")
            continue
        if d not in judge.columns:
            print(f"  (judge file has no '{d}' column — skipped)")
            continue
        m = (judge[["item_id", d]].rename(columns={d: "judge"})
             .merge(human[["item_id", d]].rename(columns={d: "human"}),
                    on="item_id").dropna())
        if len(m) < 3:
            print(f"  (too few paired items for '{d}' — skipped)")
            continue
        j, h = m["judge"].astype(float), m["human"].astype(float)
        rho, p_s = stats.spearmanr(h, j)
        r,   p_p = stats.pearsonr(h, j)
        tau, p_k = stats.kendalltau(h, j)
        rows.append({"dimension": d, "n": len(m),
                     "spearman_rho": round(rho, 3), "spearman_p": round(p_s, 4),
                     "pearson_r":    round(r,   3), "pearson_p":   round(p_p, 4),
                     "kendall_tau":  round(tau, 3), "kendall_p":   round(p_k, 4)})

    table = pd.DataFrame(rows)
    cor_path = judge_path.replace("_judge_scores.csv", "_correlation.csv")
    if cor_path == judge_path:
        cor_path = judge_path.rsplit(".", 1)[0] + "_correlation.csv"
    table.to_csv(cor_path, index=False)
    print("\nHuman-vs-Judge correlation (Spearman is the primary figure):")
    print(table.to_string(index=False) if not table.empty else "  (nothing to report)")
    print(f"\nSaved -> {cor_path}")
    return cor_path


# ─────────────────────────────────────────────────────────────────────────────
# 7. AGGREGATE SUMMARY  (mean score per model × prompt_type)
# ─────────────────────────────────────────────────────────────────────────────
def aggregate(judge_path: str) -> None:
    df = pd.read_csv(judge_path)
    group_cols = [c for c in [COL_DATASET, "passage_variant", "strategy",
                               "prompt_type", COL_MODEL] if c in df.columns]
    if not group_cols:
        print("No grouping columns found — skipping aggregate.")
        return
    agg = (df.groupby(group_cols)[DIMENSIONS]
             .mean().round(3).reset_index())
    agg_path = judge_path.replace("_judge_scores.csv", "_aggregate.csv")
    agg.to_csv(agg_path, index=False)
    print(f"\nAggregate means per condition -> {agg_path}")
    with pd.option_context("display.max_rows", 200, "display.width", 160):
        print(agg.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="LLM-as-judge scoring pipeline (Azure gpt-5.5-1)")
    ap.add_argument("--build-input", action="store_true",
                    help="Build a judge-ready input CSV from the eval xl files and exit. "
                         "Output: llm_judge_results/judge_input_from_evalxl.csv")
    ap.add_argument("--eval-xl-dir", default=EVAL_XL_DIR,
                    help=f"Path to 'eval xl' folder (default: {EVAL_XL_DIR})")
    ap.add_argument("--no-squad-all-q", action="store_true",
                    help="Score only q1 for SQuAD instead of all 5 questions")
    ap.add_argument("--exclude-existing", default=None, metavar="PATH",
                    help="Path to existing judge input CSV; sampled rows in that file "
                         "will NOT be re-sampled in this run (use to add new rows)")
    ap.add_argument("--input",    default=DEFAULT_INPUT,
                    help="generated-questions .xlsx or .csv (default: RAGAS_input_by_dataset.xlsx)")
    ap.add_argument("--sheet",    default=None,
                    help="Sheet name to evaluate (EduProbe_long | EduProbe_short | "
                         "EduProbe_wop | KhanQ | SQuAD)")
    ap.add_argument("--dataset",  default=None,
                    help="Fallback dataset label (squad|khanq|eduprobe) if no dataset column")
    ap.add_argument("--sample-n", type=int, default=30,
                    help="Items to sample per (model × prompt_type) cell (default 30). "
                         "Use 0 to disable stratified sampling and score everything.")
    ap.add_argument("--limit",    type=int, default=None,
                    help="Hard cap on total rows (useful for test runs, e.g. --limit 10)")
    ap.add_argument("--human",    default=None,
                    help="Human panel scores .xlsx/.csv for correlation analysis")
    ap.add_argument("--correlate-only", action="store_true",
                    help="Skip scoring; only run correlation on existing *_judge_scores.csv")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="Skip scoring; only print aggregate means from existing scores CSV")
    args = ap.parse_args()

    # derive output path from input filename (not sheet name) when input is a flat file
    input_base = os.path.splitext(os.path.basename(args.input))[0]
    sheet_tag = (args.sheet or input_base).replace(" ", "_")
    out_path = os.path.join(OUTPUT_DIR, f"{sheet_tag}_judge_scores.csv")

    if args.correlate_only:
        if args.human:
            correlate(out_path, args.human)
        else:
            print("--correlate-only requires --human <path>")
        return

    if args.build_input:
        squad_all_q = not args.no_squad_all_q
        judge_input = build_judge_input(
            eval_xl_dir=args.eval_xl_dir,
            sample_n=args.sample_n,
            squad_all_q=squad_all_q,
            exclude_path=args.exclude_existing,
        )
        print(f"\nNow run the judge on this file:")
        print(f"  python llm_judge_pipeline.py --input \"{judge_input}\" --sample-n 0")
        return

    if args.aggregate_only:
        aggregate(out_path)
        return

    # load
    df = load_sheet(args.input, args.sheet)
    print(f"Loaded {len(df)} rows from "
          f"{'sheet=' + args.sheet if args.sheet else args.input}")

    # fill dataset column if absent
    if COL_DATASET not in df.columns and args.dataset:
        df[COL_DATASET] = args.dataset

    # stratified sample
    if args.sample_n and args.sample_n > 0:
        df = stratified_sample(df, n=args.sample_n)
        print(f"After stratified sampling (n={args.sample_n} per cell): {len(df)} rows")
    else:
        # still filter skip_no_answer + qa1
        if COL_EVAL_SCOPE in df.columns:
            df = df[df[COL_EVAL_SCOPE] != "skip_no_answer"]
        if COL_QA_INDEX in df.columns:
            df = df[df[COL_QA_INDEX].astype(str).str.strip().str.match(r"^q[a]?\d+$")]
        print(f"After filtering (no sampling): {len(df)} rows")

    # hard cap
    if args.limit and args.limit > 0:
        df = df.head(args.limit)
        print(f"Capped to first {args.limit} rows (--limit)")

    print(f"Scoring {len(df)} items with {MODEL} (concurrency={CONCURRENCY})…\n")
    judge_path = score_file(df, out_path)

    aggregate(judge_path)

    if args.human:
        correlate(judge_path, args.human)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Generation and scoring for the benchmark datasets (EduProbe, KhanQ, SQuAD).

The input is the shipped prompt file of each dataset. A prompt already contains everything the model
sees, including retrieved background and in-context examples. src/pipeline_textbook.py does the same
for the history textbook.

Stages
------
    prompts   check the prompt files and count the prompts
    generate  run each model over the prompts   -> results/generation_outputs/<dataset>/calls_<model>.jsonl
    evaluate  score the first question of every new output -> results/<dataset>_new_metrics.csv

Without --execute, generate only prints what it would do.

Models and keys (environment variables)
---------------------------------------
    gpt4o         OPENAI_API_KEY (optional OPENAI_MODEL), or AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_KEY
                  and AZURE_OPENAI_DEPLOYMENT
    gemini        GEMINI_API_KEY (optional GEMINI_MODEL)
    llama         local: meta-llama/Llama-3.1-8B-Instruct (gated: accept its licence on Hugging Face)
    flan_t5       local: google/flan-t5-large
    t5_finetuned  local: ShraddhaSarode/t5-large-eduprobe-aqg

Gemini, GPT-4o and Llama use temperature 0.4 and at most 1,024 new tokens. The two T5 models read the
first 512 tokens of the prompt and use beam search (4 beams, at most 256 new tokens, no repeated trigram).

Usage, from the repository root
-------------------------------
    python src/pipeline_datasets.py --stage prompts
    python src/pipeline_datasets.py --stage generate                                    # plan only
    python src/pipeline_datasets.py --stage generate --execute --models gemini --limit 5
    python src/pipeline_datasets.py --stage evaluate --datasets khanq
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
PROMPTS_DIR = ROOT / "data" / "generation_prompts"
OUT_DIR = ROOT / "results" / "generation_outputs"

PROMPT_FILES = {
    "eduprobe": PROMPTS_DIR / "eduprobe_prompts.csv.gz",
    "squad":    PROMPTS_DIR / "squad_prompts.csv.gz",
    "khanq":    PROMPTS_DIR / "khanq_prompts.csv.gz",
}

API_MODELS = ["gpt4o", "gemini"]
LOCAL_MODELS = ["llama", "flan_t5", "t5_finetuned"]
LOCAL_IDS = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "flan_t5": "google/flan-t5-large",
    "t5_finetuned": "ShraddhaSarode/t5-large-eduprobe-aqg",
}

TEMPERATURE = 0.4
MAX_TOKENS = 1024
TIMEOUT = 120
MAX_ATTEMPTS = 7
STOP_AFTER_FAILURES = 20
CONCURRENCY = {"gpt4o": 4, "gemini": 8}
T5_MAX_INPUT = 512
T5_DECODE = dict(max_new_tokens=256, num_beams=4, early_stopping=True, no_repeat_ngram_size=3)
DONE = {"ok", "truncated", "blocked"}

# ======================================================================================
# Stage 1 - prompts
# ======================================================================================

def load_prompts(dataset: str) -> pd.DataFrame:
    path = PROMPT_FILES[dataset]
    if not path.exists():
        sys.exit(f"missing prompt file: {path}")
    df = pd.read_csv(path, dtype=str).fillna("")
    need = {"prompt_id", "strategy", "prompt"}
    if not need <= set(df.columns):
        sys.exit(f"{path.name} is missing columns {need - set(df.columns)}")
    if df["prompt_id"].duplicated().any():
        sys.exit(f"{path.name} has duplicate prompt_id values")
    if (df["prompt"].str.strip() == "").any():
        sys.exit(f"{path.name} has empty prompt rows")
    return df


def stage_prompts(datasets, execute) -> None:
    for d in datasets:
        df = load_prompts(d)
        by_strat = df["strategy"].value_counts().to_dict()
        extra = " variants=" + str(sorted(df["variant"].unique())) if "variant" in df.columns else ""
        print(f"  {d:9s} {len(df):>6d} prompts | {len(by_strat)} strategies{extra}")
        for s, n in sorted(by_strat.items()):
            print(f"      {s:28s} {n}")


# ======================================================================================
# Stage 2 - generate
# ======================================================================================

class Fatal(Exception):
    """Wrong key/model/request: retrying cannot help."""


class Blocked(Exception):
    """Provider refused the prompt or output (content filter)."""


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _post(session, url, headers, body):
    r = session.post(url, headers=headers, json=body, timeout=TIMEOUT)
    if r.status_code == 200:
        return r.json()
    detail = " ".join(r.text.split())[:300]
    if r.status_code == 400 and re.search(r"content.?filter|content_policy|responsible ?ai", detail, re.I):
        raise Blocked(detail)
    if r.status_code in (400, 401, 402, 403, 404, 422):
        raise Fatal(f"HTTP {r.status_code}: {detail}")
    err = RuntimeError(f"HTTP {r.status_code}: {detail}")
    try:
        err.retry_after = float(r.headers.get("retry-after", ""))
    except ValueError:
        pass
    raise err


def _chat(session, url, headers, model, prompt):
    body = {"messages": [{"role": "user", "content": prompt}],
            "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS}
    if model:
        body["model"] = model
    j = _post(session, url, headers, body)
    choice = j["choices"][0]
    finish = choice.get("finish_reason")
    if finish == "content_filter":
        raise Blocked("output stopped by content filter")
    usage = j.get("usage") or {}
    return {"text": (choice["message"].get("content") or "").strip(), "finish": finish,
            "truncated": finish == "length", "model_returned": j.get("model"),
            "in_tokens": usage.get("prompt_tokens"), "out_tokens": usage.get("completion_tokens")}


def _need(name):
    v = os.environ.get(name, "").strip()
    if not v:
        raise Fatal(f"environment variable {name} is not set")
    return v


def make_provider(model):
    """Return (requested_model_id, call(session, prompt) -> dict) for an API model."""
    env = os.environ.get
    if model == "gpt4o" and env("AZURE_OPENAI_ENDPOINT"):
        endpoint, key, dep = _need("AZURE_OPENAI_ENDPOINT"), _need("AZURE_OPENAI_KEY"), _need("AZURE_OPENAI_DEPLOYMENT")
        ver = env("AZURE_OPENAI_API_VERSION", "2024-10-21")
        url = f"{endpoint.rstrip('/')}/openai/deployments/{dep}/chat/completions?api-version={ver}"
        return f"azure:{dep}", lambda s, p: _chat(s, url, {"api-key": key}, None, p)
    if model == "gpt4o":
        key, name = _need("OPENAI_API_KEY"), env("OPENAI_MODEL", "gpt-4o")
        url = env("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        return name, lambda s, p: _chat(s, url, {"Authorization": f"Bearer {key}"}, name, p)
    keys = [k.strip() for k in (env("GEMINI_API_KEYS") or env("GEMINI_API_KEY") or "").split(",") if k.strip()]
    if not keys:
        raise Fatal("GEMINI_API_KEYS or GEMINI_API_KEY is not set")
    name = env("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
    base = env("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    cycle, lock = itertools.cycle(keys), threading.Lock()

    def gemini(session, prompt):
        with lock:
            key = next(cycle)
        j = _post(session, f"{base}/models/{name}:generateContent", {"x-goog-api-key": key},
                  {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                   "generationConfig": {"temperature": TEMPERATURE, "maxOutputTokens": MAX_TOKENS}})
        if (j.get("promptFeedback") or {}).get("blockReason"):
            raise Blocked("prompt blocked: " + j["promptFeedback"]["blockReason"])
        cand = (j.get("candidates") or [{}])[0]
        finish = cand.get("finishReason")
        if finish in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"):
            raise Blocked(f"output stopped: {finish}")
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(x.get("text", "") for x in parts if not x.get("thought")).strip()
        usage = j.get("usageMetadata") or {}
        return {"text": text, "finish": finish, "truncated": finish == "MAX_TOKENS",
                "model_returned": j.get("modelVersion"),
                "in_tokens": usage.get("promptTokenCount"), "out_tokens": usage.get("candidatesTokenCount")}

    return name, gemini


_tls = threading.local()


def _one_api_call(call, prompt):
    import requests
    if not hasattr(_tls, "session"):
        _tls.session = requests.Session()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = time.perf_counter()
        try:
            res = call(_tls.session, prompt)
            res["status"] = "truncated" if res.pop("truncated") else "ok"
            if not res["text"]:
                raise RuntimeError(f"empty output (finish {res.get('finish')})")
            res.update(seconds=round(time.perf_counter() - started, 3), attempts=attempt, error=None)
            return res
        except Blocked as exc:
            return {"status": "blocked", "text": "", "error": str(exc), "attempts": attempt}
        except Fatal:
            raise
        except Exception as exc:
            if attempt == MAX_ATTEMPTS:
                return {"status": "failed", "text": "", "error": f"{type(exc).__name__}: {exc}"[:400], "attempts": attempt}
            pause = getattr(exc, "retry_after", None) or min(2 ** attempt, 60)
            time.sleep(pause + random.uniform(0, 1))


def _read_log(path):
    latest = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").split("\n"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            latest[rec["prompt_id"]] = rec
    return latest


def _generate_api(dataset, model, df, args):
    try:
        requested, call = make_provider(model)
    except Fatal as exc:
        print(f"  [{dataset}/{model}] skipped: {exc}")
        return
    out = OUT_DIR / dataset
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / f"calls_{model}.jsonl"
    log = _read_log(log_path)
    items = [{"prompt_id": r.prompt_id, "strategy": r.strategy, "prompt": r.prompt, "sha": _sha(r.prompt)}
             for r in df.itertuples()]
    todo = [it for it in items
            if not (log.get(it["prompt_id"]) and log[it["prompt_id"]].get("prompt_sha1") == it["sha"]
                    and log[it["prompt_id"]]["status"] in DONE)]
    if args.limit:
        todo = todo[: args.limit]
    workers = args.concurrency or CONCURRENCY[model]
    print(f"  [{dataset}/{model}] {len(todo)} prompts to send (model {requested}, concurrency {workers})", flush=True)
    if not todo:
        return
    queue, running, failures, stop = iter(todo), {}, 0, None
    with open(log_path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(workers) as pool:
        if fh.tell():
            fh.write("\n")
        while True:
            while not stop and len(running) < workers:
                it = next(queue, None)
                if it is None:
                    break
                running[pool.submit(_one_api_call, call, it["prompt"])] = it
            if not running:
                break
            ready, _ = wait(running, timeout=0.5, return_when=FIRST_COMPLETED)
            for fut in ready:
                it = running.pop(fut)
                try:
                    res = fut.result()
                except Fatal as exc:
                    stop = str(exc)
                    continue
                rec = {"prompt_id": it["prompt_id"], "dataset": dataset, "model": model,
                       "model_requested": requested, "strategy": it["strategy"], "prompt_sha1": it["sha"],
                       "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **res}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                failures = failures + 1 if res["status"] == "failed" else 0
                if failures >= STOP_AFTER_FAILURES:
                    stop = f"{failures} prompts in a row failed"
    if stop:
        print(f"  [{dataset}/{model}] STOPPED: {stop}")


def load_local(model):
    """Return generate(prompt) -> text for a local model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
    name, device = LOCAL_IDS[model], "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(name)
    cls = AutoModelForCausalLM if model == "llama" else AutoModelForSeq2SeqLM
    net = cls.from_pretrained(name, dtype=dtype).to(device).eval()

    @torch.inference_mode()
    def generate(prompt):
        if model == "llama":
            enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True).to(device)
            out = net.generate(**enc, max_new_tokens=MAX_TOKENS, do_sample=True, temperature=TEMPERATURE,
                               pad_token_id=tok.eos_token_id)[0][enc["input_ids"].shape[1]:]
        else:
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=T5_MAX_INPUT).to(device)
            out = net.generate(**enc, **T5_DECODE)[0]
        return tok.decode(out, skip_special_tokens=True).strip()

    return generate


def _generate_local(dataset, model, df, args):
    out = OUT_DIR / dataset
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / f"calls_{model}.jsonl"
    done = {k for k, rec in _read_log(log_path).items() if rec["status"] in DONE}
    items = [(r.prompt_id, r.strategy, r.prompt) for r in df.itertuples() if r.prompt_id not in done]
    if args.limit:
        items = items[: args.limit]
    print(f"  [{dataset}/{model}] {len(items)} prompts to run with {LOCAL_IDS[model]}", flush=True)
    if not items:
        return
    generate = load_local(model)
    with open(log_path, "a", encoding="utf-8") as fh:
        for pid, strat, prompt in items:
            text = generate(prompt)
            rec = {"prompt_id": pid, "dataset": dataset, "model": model, "model_requested": LOCAL_IDS[model],
                   "strategy": strat, "prompt_sha1": _sha(prompt), "status": "ok" if text else "failed",
                   "text": text, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()


def stage_generate(datasets, execute, args) -> None:
    for d in datasets:
        df = load_prompts(d)
        for m in args.models:
            if not execute:
                where = "a local model" if m in LOCAL_MODELS else "the provider API"
                print(f"  [{d}/{m}] would read {PROMPT_FILES[d].name} ({len(df)} prompts) via {where}"
                      f" -> results/generation_outputs/{d}/calls_{m}.jsonl")
                continue
            if m in LOCAL_MODELS:
                _generate_local(d, m, df, args)
            else:
                _generate_api(d, m, df, args)


# ======================================================================================
# Stage 3 - evaluate
# ======================================================================================

# Optional category label before the Qn marker. Accepts any word label — e.g. EduProbe
# uses (Factual)/(Cause)/(Procedural), KhanQ RAG uses (Consequence) — so none leak into q1.
QSPLIT = re.compile(r"(?:^|\n)\s*(?:\(?[A-Za-z][A-Za-z ]*\)?\s*)?Q\d*\s*[:.\-]\s*", re.I)


def parse_questions(text: str):
    """Split a raw model output into its question strings (q1..qN)."""
    if not text:
        return []
    parts = [p.strip() for p in QSPLIT.split(text) if p.strip()]
    qs = []
    for p in parts:
        q = re.split(r"\n\s*A\d*\s*[:.\-]", p, maxsplit=1)[0].strip()   # drop any answer line
        if q:
            qs.append(q)
    return qs or [text.strip()]


def load_outputs(dataset: str) -> pd.DataFrame:
    rows = []
    d = OUT_DIR / dataset
    for path in sorted(d.glob("calls_*.jsonl")) if d.exists() else []:
        for pid, rec in _read_log(path).items():
            if rec.get("status") in ("ok", "truncated"):
                qs = parse_questions(rec.get("text", ""))
                rows.append({"prompt_id": pid, "model": rec["model"], "strategy": rec.get("strategy", ""),
                             "q1": qs[0] if qs else ""})
    return pd.DataFrame(rows)


def load_references(dataset) -> dict:
    """prompt_id -> list of reference questions, from the shipped metric file."""
    m = pd.read_csv(ROOT / "data" / "Evaluation" / f"{dataset}_automated_metrics.csv.gz",
                    usecols=["prompt_id", "reference_question"]).dropna().drop_duplicates("prompt_id")
    return {r.prompt_id: json.loads(r.reference_question) if r.reference_question.startswith("[")
            else [r.reference_question] for r in m.itertuples()}


def stage_evaluate(datasets, execute, args) -> None:
    from automated_metrics import score
    for d in datasets:
        outputs = load_outputs(d)
        if outputs.empty:
            print(f"  [{d}] no new outputs (run --stage generate --execute first)")
            continue
        refs = load_references(d)
        sub = outputs[outputs["prompt_id"].isin(refs) & (outputs["q1"] != "")].reset_index(drop=True)
        scored = pd.concat([sub, score(sub["q1"].tolist(), [refs[p] for p in sub["prompt_id"]],
                                       bertscore=not args.no_bertscore)], axis=1)
        path = ROOT / "results" / f"{d}_new_metrics.csv"
        scored.to_csv(path, index=False)
        print(f"  [{d}] wrote {path.relative_to(ROOT)} ({len(scored)} rows)")
        print(scored.groupby(["strategy", "model"]).mean(numeric_only=True).round(4).to_string())


# ======================================================================================

STAGES = {"prompts": stage_prompts, "generate": stage_generate, "evaluate": stage_evaluate}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=list(STAGES), default="prompts")
    ap.add_argument("--datasets", nargs="+", choices=list(PROMPT_FILES), default=list(PROMPT_FILES))
    ap.add_argument("--models", nargs="+", choices=API_MODELS + LOCAL_MODELS, default=API_MODELS + LOCAL_MODELS)
    ap.add_argument("--limit", type=int, help="cap prompts per (dataset, model) for a pilot")
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--no-bertscore", action="store_true", help="skip BERTScore in the evaluate stage")
    ap.add_argument("--execute", action="store_true", help="run the models; without it, generate prints the plan")
    args = ap.parse_args(argv)

    if args.stage == "prompts":
        stage_prompts(args.datasets, args.execute)
    else:
        STAGES[args.stage](args.datasets, args.execute, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

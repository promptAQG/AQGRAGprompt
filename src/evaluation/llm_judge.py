#!/usr/bin/env python3
"""Score questions with the LLM judge, or assign each question a Bloom level.

Run from the repository root (needs OPENAI_API_KEY):

    python src/evaluation/llm_judge.py rubric questions.csv --limit 5
    python src/evaluation/llm_judge.py bloom  questions.csv
    python src/evaluation/llm_judge.py rubric questions.csv --dry-run     # print the first request only

The input CSV needs the columns `generated_question` and `context` (or `passage`). The rubric also
reads `dataset`, which selects the answerability rule, and `strategy`, which is sent as a label unless
--hide-strategy is given. The model that wrote the question is never sent.
Writes results/<input name>_<task>.csv after every reply; a second run continues where the first stopped.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

from common import DIMENSIONS, LEVELS, RESULTS

MODEL = "gpt-5.5-2026-04-23"

RUBRIC = """You are an expert evaluator of automatically generated educational questions.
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

EXTRACTIVE = ("EXTRACTIVE answerability: the question is answerable ONLY if its answer "
              "is a text span directly extractable from the passage.")
INFERENTIAL = ("SUPPORTED/INFERENTIAL answerability: the question is answerable if a student "
               "could reasonably respond using the logic and information of the passage, "
               "even if no exact span exists.")

BLOOM = ("You classify an educational question by the single Bloom's revised-taxonomy level it mainly "
         "targets. Levels: Remember (recall a stated fact), Understand (explain/summarise), Apply (use in a "
         "new concrete situation), Analyze (compare/relate/find causes), Evaluate (judge/justify with criteria), "
         "Create (design/compose/propose new). Judge the question only. "
         'Return ONLY JSON: {"bloom_level": "<one of the six>"}.')


def messages(task, row, hide_strategy):
    passage, question = row.get("context") or row.get("passage"), row["generated_question"]
    if task == "bloom":
        system, user = BLOOM, f"PASSAGE:\n{passage}\n\nQUESTION:\n{question}\n\nReturn the JSON now."
    else:
        rule = EXTRACTIVE if str(row.get("dataset", "")).lower().startswith("squad") else INFERENTIAL
        label = "" if hide_strategy or not row.get("strategy") else f"\nPROMPT STRATEGY: {row['strategy']}\n"
        system = RUBRIC
        user = (f"DATASET ANSWERABILITY RULE: {rule}\n\nPASSAGE:\n{passage}\n{label}"
                f"\nGENERATED QUESTION:\n{question}\n\nReturn the JSON scores now.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def ask(client, body, attempts=5):
    for attempt in range(1, attempts + 1):
        try:
            return client.chat.completions.create(**body)
        except Exception as error:
            if "temperature" in str(error).lower() and "temperature" in body:
                body = {k: v for k, v in body.items() if k != "temperature"}    # some models accept only the default
            elif attempt == attempts or getattr(error, "status_code", None) in (400, 401, 403, 404):
                raise
            else:
                time.sleep(min(2 ** attempt, 60))
    raise RuntimeError("no reply")


def parse(task, text):
    found = re.search(r"\{.*\}", text or "", flags=re.S)
    try:
        reply = json.loads(found.group(0)) if found else {}
    except json.JSONDecodeError:
        reply = {}
    if task == "bloom":
        level = str(reply.get("bloom_level", "")).strip().title()
        return {"llm_bloom_level": level if level in LEVELS else ""}
    valid = lambda v: v if isinstance(v, int) and 1 <= v <= 5 else ""
    return {d: valid(reply.get(d)) for d in DIMENSIONS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["rubric", "bloom"])
    ap.add_argument("input", type=Path)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--hide-strategy", action="store_true", help="do not send the strategy label")
    ap.add_argument("--dry-run", action="store_true", help="print the first request and stop")
    a = ap.parse_args()
    rows = pd.read_csv(a.input, dtype=str, keep_default_na=False)
    if "generated_question" not in rows or not {"context", "passage"} & set(rows.columns):
        sys.exit("the input needs the columns generated_question and context (or passage)")
    rows = rows.to_dict("records")[:a.limit]
    if a.dry_run:
        for m in messages(a.task, rows[0], a.hide_strategy):
            print(f"--- {m['role']}\n{m['content']}\n")
        return
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("set OPENAI_API_KEY first")
    from openai import OpenAI
    client = OpenAI()
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{a.input.name.split('.')[0]}_{a.task}.csv"
    done = set(pd.read_csv(out).row) if out.exists() else set()
    with open(out, "a", newline="", encoding="utf-8") as fh:
        fields = ["row", "generated_question"] + (["llm_bloom_level"] if a.task == "bloom" else DIMENSIONS)
        writer = csv.DictWriter(fh, fields + ["judge_model", "input_tokens", "output_tokens"])
        if not done:
            writer.writeheader()
        for i, row in enumerate(rows):
            if i in done:
                continue
            reply = ask(client, {"model": a.model, "messages": messages(a.task, row, a.hide_strategy),
                                 "response_format": {"type": "json_object"}, "temperature": 0})
            writer.writerow({"row": i, "generated_question": row["generated_question"],
                             **parse(a.task, reply.choices[0].message.content), "judge_model": reply.model,
                             "input_tokens": reply.usage.prompt_tokens, "output_tokens": reply.usage.completion_tokens})
            fh.flush()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

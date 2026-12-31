#!/usr/bin/env python3
"""
Generation for the history textbook (30 queries).

The input is data/generation_prompts/textbook_prompts.csv.gz. Its column `evaluation` names the two
prompt sets: `references` (scored against the textbook's own questions) and `rubric` (rated by the LLM
judge and the human evaluators). GPT-4o, Gemini and Llama run every strategy. In the `references` set
FLAN-T5 and the fine-tuned T5 have their own short prompt, the strategy `local_single_question`.

Models, keys and decoding settings are those of src/pipeline_datasets.py.

Usage, from the repository root
-------------------------------
    python src/pipeline_textbook.py --stage prompts
    python src/pipeline_textbook.py --stage generate                                    # plan only
    python src/pipeline_textbook.py --stage generate --execute --models gemini --limit 5

src/build_textbook_prompts.py builds the prompts, src/evaluation/ holds the evaluation scripts.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_datasets as base  # noqa: E402

PROMPT_FILE = base.PROMPTS_DIR / "textbook_prompts.csv.gz"


def load_prompts(evaluation=None):
    df = pd.read_csv(PROMPT_FILE, dtype=str)
    return df[df.evaluation == evaluation] if evaluation else df


def prompts_for(model, df):
    own = (df.evaluation == "references") & (df.strategy == "local_single_question")
    if model in ("flan_t5", "t5_finetuned"):
        return df[(df.evaluation == "rubric") | (own & df.prompt_id.str.endswith(model))]
    return df[~own]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["prompts", "generate"], default="prompts")
    ap.add_argument("--evaluation", choices=["references", "rubric"], help="use one prompt set only")
    models = base.API_MODELS + base.LOCAL_MODELS
    ap.add_argument("--models", nargs="+", choices=models, default=models)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--execute", action="store_true", help="run the models; without it, generate prints the plan")
    args = ap.parse_args()
    df = load_prompts(args.evaluation)
    if args.stage == "prompts":
        print(df.groupby(["evaluation", "strategy"]).agg(prompts=("prompt", "size"), queries=("query_id", "nunique")).to_string())
        return
    for model in args.models:
        mine = prompts_for(model, df)
        if not args.execute:
            print(f"  [textbook/{model}] would run {len(mine)} prompts -> results/generation_outputs/textbook/calls_{model}.jsonl")
        elif model in base.LOCAL_MODELS:
            base._generate_local("textbook", model, mine, args)
        else:
            base._generate_api("textbook", model, mine, args)


if __name__ == "__main__":
    main()

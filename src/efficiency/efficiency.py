#!/usr/bin/env python3
"""Token use and list-price cost of generation and judging, from the shipped token counts.

Run from the repository root:

    python src/efficiency/efficiency.py           # cost tables
    python src/efficiency/efficiency.py count     # GPT-4o tokens of the shipped prompts (needs tiktoken)

Reads:   data/Evaluation/token_counts.csv, judge_token_usage.csv
Writes:  results/cost_by_model.csv, cost_by_model_dataset.csv, fitrag_token_savings.csv, judge_token_usage.csv

Input tokens were counted from the stored prompts and output tokens from the stored outputs with each
model's own tokenizer. Prices are public list prices in USD per million tokens, not billed amounts.
Llama ran locally, so it has no API cost. Prompts of failed calls are not charged.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from common import DATA, EVAL, write  # noqa: E402

PRICES = {"gpt4o": (2.50, 10.00), "gemini": (0.25, 1.50)}      # input, output


def add_cost(t):
    price = lambda i: t.index.get_level_values("model").map(lambda m: PRICES.get(m, (0, 0))[i]).to_numpy()
    t["input_cost_usd"] = t.input_tokens * price(0) / 1e6
    t["output_cost_usd"] = t.output_tokens * price(1) / 1e6
    t["cost_usd"] = t.input_cost_usd + t.output_cost_usd
    return t


def costs():
    t = pd.read_csv(EVAL / "token_counts.csv")
    t["input_tokens"] -= t.failed_input_tokens
    columns = ["outputs", "input_tokens", "output_tokens"]
    by_model = add_cost(t.groupby("model")[columns].sum())
    by_model["usd_per_million_tokens"] = by_model.cost_usd / (by_model.input_tokens + by_model.output_tokens) * 1e6
    write(by_model.round(2).reset_index(), "cost_by_model.csv")
    print(by_model.round(2).to_string())
    print(f"total {by_model.outputs.sum():,} outputs, {by_model.input_tokens.sum() / 1e6:.1f}M input and "
          f"{by_model.output_tokens.sum() / 1e6:.1f}M output tokens, USD {by_model.cost_usd.sum():.2f}\n")
    write(add_cost(t.groupby(["model", "dataset"])[columns].sum()).round(2).reset_index(), "cost_by_model_dataset.csv")

    book = t[t.dataset == "Textbook"].copy()
    book["fitrag"] = book.strategy.str.endswith("_fitrag")
    book["base"] = book.strategy.str.replace("_fitrag", "")
    book["mean_input"] = book.input_tokens / book.prompts
    wide = book.pivot(index=["model", "base"], columns="fitrag", values="mean_input").dropna()
    wide.columns = ["mean_input_tokens", "mean_input_tokens_fitrag"]
    wide["reduction_pct"] = 100 * (1 - wide.mean_input_tokens_fitrag / wide.mean_input_tokens)
    write(wide.round(1).reset_index(), "fitrag_token_savings.csv")

    j = pd.read_csv(EVAL / "judge_token_usage.csv")
    total = j[["calls", "input_tokens", "output_tokens"]].sum()
    j.loc[len(j)] = ["All logged calls", *total]
    j["mean_input"], j["mean_output"] = j.input_tokens / j.calls, j.output_tokens / j.calls
    write(j.round(1), "judge_token_usage.csv")
    print("\nLLM judge, calls with logged token use\n" + j.round(1).to_string(index=False))


def count():
    import tiktoken
    encoder = tiktoken.get_encoding("o200k_base")
    rows = []
    for path in sorted((DATA / "generation_prompts").glob("*.csv.gz")):
        p = pd.read_csv(path)
        p["tokens"] = [len(x) for x in encoder.encode_ordinary_batch(p.prompt.astype(str).tolist())]
        keys = [c for c in ("variant", "evaluation") if c in p] + ["strategy"]
        rows.append(p.groupby(keys).tokens.agg(["size", "mean", "max"]).reset_index()
                    .assign(dataset=path.name.split("_")[0]))
    out = pd.concat(rows).rename(columns={"size": "prompts", "mean": "mean_tokens", "max": "max_tokens"})
    write(out.round(1), "prompt_tokens_gpt4o.csv")
    print(out.round(1).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="cost", choices=["cost", "count"])
    costs() if ap.parse_args().command == "cost" else count()


if __name__ == "__main__":
    main()

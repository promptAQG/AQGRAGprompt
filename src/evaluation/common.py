"""Paths, names and small statistics helpers shared by the evaluation scripts."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
EVAL = DATA / "Evaluation"
RESULTS = ROOT / "results"

API_MODELS = ["gemini", "gpt4o", "llama"]
METRICS = ["BLEU4", "ROUGEL", "METEOR", "ChrF", "BERTScore"]
DIMENSIONS = ["grammaticality", "relevance", "complexity", "answerability", "faithfulness", "usefulness"]
RETRIEVERS = ["bm25", "dense", "hybrid", "rrf", "reranked"]
LEVELS = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]


def write(frame, name, index=False):
    RESULTS.mkdir(exist_ok=True)
    frame.to_csv(RESULTS / name, index=index)
    print(f"wrote results/{name} ({len(frame)} rows)")


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)).clip(max=1)
    out = np.empty(len(p))
    out[order] = adjusted
    return out


def bootstrap_ci(values, repeats=10000, seed=42):
    """95% percentile bootstrap interval of the mean."""
    x = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = np.concatenate([x[rng.integers(0, len(x), (500, len(x)))].mean(1) for _ in range(repeats // 500)])
    return np.percentile(means, [2.5, 97.5])


def agreement(a, b, low, high):
    """Exact and within-one agreement, quadratic-weighted kappa, Cohen's kappa and Spearman's rho."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    k = high - low + 1
    observed = np.zeros((k, k))
    np.add.at(observed, (a - low, b - low), 1)
    expected = np.outer(observed.sum(1), observed.sum(0)) / len(a)
    weights = (np.arange(k)[:, None] - np.arange(k)[None]) ** 2 / (k - 1) ** 2
    exact, chance = np.mean(a == b), np.trace(expected) / len(a)
    return {"n": len(a), "exact": exact, "within_one": np.mean(np.abs(a - b) <= 1),
            "weighted_kappa": 1 - (weights * observed).sum() / (weights * expected).sum(),
            "cohen_kappa": (exact - chance) / (1 - chance),
            "spearman": pd.Series(a).corr(pd.Series(b), method="spearman")}

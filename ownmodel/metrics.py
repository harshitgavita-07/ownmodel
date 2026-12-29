"""Scoring. Deliberately simple and auditable: exact match, token F1, ROUGE-L, perplexity."""
from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Sequence

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", text.strip().lower())


def token_f1(pred: str, ref: str) -> float:
    p = normalize(pred).split()
    r = normalize(ref).split()
    if not p or not r:
        return 1.0 if p == r else 0.0
    common = Counter(p) & Counter(r)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(r)
    return 2 * precision * recall / (precision + recall)


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    p, r = normalize(pred).split(), normalize(ref).split()
    if not p or not r:
        return 1.0 if p == r else 0.0
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, ref: str) -> float:
    return 1.0 if normalize(pred) == normalize(ref) else 0.0


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(xs: Sequence[float], iters: int = 1000, alpha: float = 0.05, seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap over examples. Deterministic given the seed."""
    if not xs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(xs)
    means = []
    for _ in range(iters):
        means.append(sum(xs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * iters)]
    hi = means[int((1 - alpha / 2) * iters) - 1]
    return (lo, hi)


def score_predictions(preds: Sequence[str], refs: Sequence[str]) -> dict:
    em = [exact_match(p, r) for p, r in zip(preds, refs)]
    f1 = [token_f1(p, r) for p, r in zip(preds, refs)]
    rl = [rouge_l(p, r) for p, r in zip(preds, refs)]
    out = {}
    for name, xs in (("exact_match", em), ("token_f1", f1), ("rouge_l", rl)):
        lo, hi = bootstrap_ci(xs)
        out[name] = {"mean": mean(xs), "ci95": [lo, hi], "n": len(xs)}
    return out


def perplexity(nll_sum: float, tokens: int) -> float:
    if tokens <= 0:
        return float("inf")
    return math.exp(min(nll_sum / tokens, 50.0))

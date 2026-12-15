"""Stability and recovery metrics for importance vectors."""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


def top_k(v: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest entries (ties broken by index, deterministic)."""
    order = np.lexsort((np.arange(len(v)), -v))
    return order[:k]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def jaccard_topk(a: np.ndarray, b: np.ndarray, k: int) -> float:
    sa, sb = set(top_k(a, k).tolist()), set(top_k(b, k).tolist())
    return len(sa & sb) / len(sa | sb)


def kuncheva_topk(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Kuncheva consistency index of two size-k subsets of n features.

    Chance-corrected overlap: 0 in expectation for independent random subsets,
    1 for identical subsets, valid for 0 < k < n.
    """
    n = len(a)
    if not (0 < k < n):
        raise ValueError("need 0 < k < n")
    r = len(set(top_k(a, k).tolist()) & set(top_k(b, k).tolist()))
    return (r * n - k * k) / (k * (n - k))


def pairwise_stability(importances: List[np.ndarray], k: int) -> Dict[str, float]:
    """Mean pairwise Spearman / Jaccard@k / Kuncheva@k over all pairs of importance vectors."""
    if len(importances) < 2:
        raise ValueError("need at least two importance vectors")
    sp, ja, ku = [], [], []
    for a, b in combinations(importances, 2):
        sp.append(spearman(a, b))
        ja.append(jaccard_topk(a, b, k))
        ku.append(kuncheva_topk(a, b, k))
    return {
        "spearman": float(np.nanmean(sp)),
        "jaccard_topk": float(np.mean(ja)),
        "kuncheva_topk": float(np.mean(ku)),
    }


def recovery(importance: np.ndarray, truth_mask: np.ndarray, k: int) -> Dict[str, float]:
    """How well the ranking recovers planted drivers: AUPRC and precision@k."""
    truth_mask = np.asarray(truth_mask, dtype=bool)
    if truth_mask.sum() == 0 or truth_mask.all():
        raise ValueError("truth mask must contain both positives and negatives")
    return {
        "auprc": float(average_precision_score(truth_mask, importance)),
        "precision_at_k": float(truth_mask[top_k(importance, k)].mean()),
    }

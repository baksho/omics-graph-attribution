"""Integrated-gradients attributions and their aggregation to genes / omics / pathways.

Attribution target
------------------
Logits of a softmax classifier are only identified up to an additive function
shared by all classes, so the attribution of a single raw logit is not
meaningful. We attribute the *margin* of the predicted class c(x):

    m_c(x) = logit_c(x) - mean_{k != c} logit_k(x)

which is invariant to that gauge freedom (for two classes it is the logit
difference). The class c is fixed from the real input x and held fixed along
the integration path, so the path integral is of a single smooth function and
the completeness property  sum IG = m_c(x) - m_c(baseline)  holds.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn


def _margin(logits: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
    K = logits.shape[1]
    picked = logits.gather(1, cls[:, None]).squeeze(1)
    other_mean = (logits.sum(1) - picked) / (K - 1)
    return picked - other_mean


def integrated_gradients(
    model: nn.Module,
    X: np.ndarray,
    baseline: Optional[np.ndarray] = None,
    n_steps: int = 32,
    batch_size: int = 128,
    return_delta: bool = False,
    scalar_output: bool = False,
):
    """IG of the predicted-class margin w.r.t. the input, midpoint rule, zero baseline by default.

    X is expected to be already standardised, so the zero baseline is the
    training-mean profile. Returns (n, G, C) attributions; with
    `return_delta=True` also returns the per-sample completeness gap
    |sum IG - (m(x) - m(baseline))|.

    With `scalar_output=True` the model has a single output (e.g. a Cox log-risk) and that output itself is the
    attribution target (no margin / class is involved).
    """
    model.eval()
    X = np.asarray(X, dtype=np.float32)
    base = np.zeros_like(X[:1]) if baseline is None else np.asarray(baseline, dtype=np.float32).reshape(1, *X.shape[1:])
    alphas = (torch.arange(n_steps, dtype=torch.float32) + 0.5) / n_steps
    out = np.empty_like(X)
    delta = np.empty(len(X), dtype=np.float64)
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start:start + batch_size])
        b0 = torch.from_numpy(base).expand_as(xb)
        diff = xb - b0
        with torch.no_grad():
            logits = model(xb)
            cls = logits.argmax(1)
            m_x = logits[:, 0] if scalar_output else _margin(logits, cls)
            m_0 = model(b0.contiguous())[:, 0] if scalar_output else _margin(model(b0.contiguous()), cls)
        total = torch.zeros_like(xb)
        for a in alphas:
            point = (b0 + a * diff).clone().requires_grad_(True)
            out_p = model(point)
            m = out_p[:, 0] if scalar_output else _margin(out_p, cls)
            (grad,) = torch.autograd.grad(m.sum(), point)  # eval mode => samples independent
            total += grad
        ig = diff * total / n_steps
        out[start:start + batch_size] = ig.numpy()
        delta[start:start + batch_size] = (ig.sum((1, 2)) - (m_x - m_0)).abs().numpy()
    return (out, delta) if return_delta else out


def gene_importance(ig: np.ndarray) -> np.ndarray:
    """(n, G, C) -> (G,): mean over samples of the L1 norm over omic layers of the attribution."""
    return np.abs(ig).sum(axis=2).mean(axis=0)


def omic_importance(ig: np.ndarray) -> np.ndarray:
    """(n, G, C) -> (C,): share of total absolute attribution carried by each omic layer."""
    per = np.abs(ig).sum(axis=1).mean(axis=0)
    total = per.sum()
    return per / total if total > 0 else per


def normalize_importance(v: np.ndarray) -> np.ndarray:
    """Scale to sum 1 so importance vectors from different models are comparable."""
    s = v.sum()
    return v / s if s > 0 else v


def aggregate_ensemble(importances: List[np.ndarray]) -> np.ndarray:
    """Mean of sum-normalised importance vectors."""
    return np.mean([normalize_importance(v) for v in importances], axis=0)


def pathway_scores(gene_imp: np.ndarray, pathways: Dict[str, List[int]], agg: str = "mean") -> np.ndarray:
    """Aggregate gene importance to pathways (order follows `pathways`)."""
    if agg not in ("mean", "sum"):
        raise ValueError("agg must be 'mean' or 'sum'")
    out = np.zeros(len(pathways))
    for i, members in enumerate(pathways.values()):
        if len(members):
            vals = gene_imp[np.asarray(members, dtype=np.int64)]
            out[i] = vals.mean() if agg == "mean" else vals.sum()
    return out

"""Nested hyper-parameter selection: inner cross-validation inside the outer TRAIN rows only.

Rules (fixed before any result is looked at):
* every method gets the same number of candidate configurations and the same inner folds / seeds;
* a candidate is scored by the mean macro one-vs-rest AUROC on the inner validation folds;
* 1-SE rule: among candidates whose mean score is within one standard error of the best, take the most regularised
  one (candidates are listed from least to most regularised), i.e. prefer a robust neighbourhood to a sharp maximum;
* outer test rows are never seen (`train_idx` is all this module receives).
"""
from __future__ import annotations

import copy
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .metrics import auc
from .config import MethodSpec
from .data.dataset import OmicsDataset
from .pipeline import make_adjacency, train_member


def apply_overrides(spec: MethodSpec, overrides: Dict[str, float]) -> MethodSpec:
    out = copy.deepcopy(spec)
    for k, v in overrides.items():
        if hasattr(out.train, k):
            setattr(out.train, k, v)
        elif hasattr(out, k):
            setattr(out, k, v)
        else:
            raise KeyError(f"unknown hyper-parameter {k!r}")
    return out


def one_se_choice(scores: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
    """scores: (n_candidates, n_obs), candidates ordered from least to most regularised.
    Returns (chosen index, mean, se). Chosen = last candidate whose mean >= best mean - SE(best)."""
    scores = np.asarray(scores, float)
    n_obs = scores.shape[1]
    mean = scores.mean(1)
    se = scores.std(1, ddof=1) / np.sqrt(n_obs) if n_obs > 1 else np.zeros(len(mean))
    best = int(np.argmax(mean))
    ok = np.flatnonzero(mean >= mean[best] - se[best])
    return int(ok.max()), mean, se


def select_config(ds: OmicsDataset, spec: MethodSpec, grid: Sequence[Dict[str, float]], train_idx: np.ndarray,
                  adj_seed: int, n_folds: int = 3, n_seeds: int = 1, seed0: int = 50_000,
                  cache: Optional[str] = None) -> Tuple[int, pd.DataFrame]:
    """Inner-CV selection for one method. Returns (index into grid, table of scores)."""
    if cache and os.path.exists(cache):
        blob = json.load(open(cache))
        return blob["chosen"], pd.DataFrame(blob["table"])
    adj = make_adjacency(ds, spec.graph, seed=adj_seed) if spec.model == "gnn" else None
    y = ds.y[train_idx]
    scores = np.zeros((len(grid), n_folds * n_seeds))
    for s in range(n_seeds):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed0 + s)
        for f, (a, b) in enumerate(skf.split(np.zeros(len(y)), y)):
            tr, va = train_idx[a], train_idx[b]
            for c, ov in enumerate(grid):
                m = train_member(ds, apply_overrides(spec, ov), adj, tr, seed=seed0 + 100 * s + f)
                scores[c, s * n_folds + f] = auc(ds.y[va], m.predict_proba(ds.X[va]))
    chosen, mean, se = one_se_choice(scores)
    table = pd.DataFrame({"candidate": range(len(grid)), "overrides": [json.dumps(g) for g in grid],
                          "mean_auc": mean, "se": se, "chosen": [i == chosen for i in range(len(grid))]})
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump({"chosen": chosen, "table": table.to_dict("list")}, open(cache, "w"), default=float)
    return chosen, table


# Equal budget: 5 candidates per method, jointly over hidden size, dropout, ridge penalty and learning rate (lr only
# where it is not a no-op, i.e. for the non-convex networks). Candidates are listed from LEAST to MOST regularised; this
# ordering is a convention fixed in advance (more units / less dropout / smaller l2 / larger lr = less regularised) and
# is what the 1-SE rule uses. The grids are small and were fixed before the runs; they are not exhaustive.
# The gate method selects its L1 strength by the same rule (other settings = the GNN default).
_GNN_GRID = [
    {"hidden": 32, "dropout": 0.2, "l2": 0.03, "lr": 5e-3},
    {"hidden": 16, "dropout": 0.5, "l2": 0.03, "lr": 5e-3},
    {"hidden": 16, "dropout": 0.5, "l2": 0.1, "lr": 5e-3},
    {"hidden": 16, "dropout": 0.5, "l2": 0.3, "lr": 5e-3},
    {"hidden": 8, "dropout": 0.5, "l2": 0.3, "lr": 2e-3},
]
GRIDS = {
    "flat_linear": [{"l2": 2.0}, {"l2": 4.0}, {"l2": 8.0}, {"l2": 16.0}, {"l2": 32.0}],
    "flat_mlp": [
        {"hidden": 128, "dropout": 0.1, "l2": 0.03, "lr": 1e-3},
        {"hidden": 64, "dropout": 0.2, "l2": 0.03, "lr": 3e-4},
        {"hidden": 64, "dropout": 0.2, "l2": 0.1, "lr": 3e-4},
        {"hidden": 64, "dropout": 0.5, "l2": 0.3, "lr": 3e-4},
        {"hidden": 32, "dropout": 0.5, "l2": 0.3, "lr": 3e-4},
    ],
    "gnn_nograph": _GNN_GRID,
    "gnn_shuffled": _GNN_GRID,
    "gnn": _GNN_GRID,
    "gnn_gate": [{"l1_gate": v} for v in (0.002, 0.005, 0.02, 0.05, 0.08)],
}
SYNTHETIC_GRIDS = GRIDS   # same grids for both cohorts

# The first nested-CV version tuned only l2 with 3 candidates per method (kept for reference / reproducing v2 results).
L2_ONLY_GRIDS = {
    "flat_linear": [{"l2": 2.0}, {"l2": 8.0}, {"l2": 32.0}],
    "flat_mlp": [{"l2": 0.03}, {"l2": 0.1}, {"l2": 0.3}],
    "gnn_nograph": [{"l2": 0.03}, {"l2": 0.1}, {"l2": 0.3}],
    "gnn_shuffled": [{"l2": 0.03}, {"l2": 0.1}, {"l2": 0.3}],
    "gnn": [{"l2": 0.03}, {"l2": 0.1}, {"l2": 0.3}],
    "gnn_gate": [{"l1_gate": 0.005}, {"l1_gate": 0.02}, {"l1_gate": 0.08}],
}

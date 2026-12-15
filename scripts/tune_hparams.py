"""Small hyper-parameter search on a TUNING dataset that is disjoint from the evaluation datasets.

* Tuning dataset seed = 900 (evaluation uses seeds 0..n_datasets-1), same generator settings.
* Selection metric: mean test AUROC of a 4-member ensemble on the tuning dataset's own test split.
  Attribution stability / recovery are deliberately NOT used for selection.
* The 'gnn' hyper-parameters are shared by the ablation variants (no-graph, shuffled graph),
  so they differ from the full model only in the graph.
* Writes configs/benchmark.yaml (dataset + protocol defaults + tuned methods) and results/tuning.csv.

Usage:  python scripts/tune_hparams.py [--out configs/benchmark.yaml] [--members 3]
"""
from __future__ import annotations

import argparse
import copy
import itertools
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml

from omicsgraph.benchmark import auc
from omicsgraph.config import BenchmarkConfig, MethodSpec, config_to_dict
from omicsgraph.data.dataset import stratified_split
from omicsgraph.data.synthetic import make_synthetic
from omicsgraph.pipeline import make_adjacency, train_member

TUNING_SEED = 900

GRIDS = {
    # Weight decay is fixed to 0 and a coupled ridge penalty (train.l2) is tuned instead:
    # with Adam, decoupled decay is a poor stand-in for L2, and an early version of the linear
    # baseline that used it scored ~0.15 AUROC below sklearn's ridge logistic regression.
    "flat_linear": {"train.weight_decay": [0.0], "train.lr": [1e-3, 3e-3], "train.l2": [0.5, 2.0, 8.0, 30.0]},
    "flat_mlp": {"train.weight_decay": [0.0], "train.lr": [3e-4, 1e-3], "train.l2": [0.01, 0.1, 1.0], "dropout": [0.2, 0.5]},
    "gnn": {"train.weight_decay": [0.0], "train.lr": [2e-3, 5e-3], "train.l2": [1e-3, 1e-2, 1e-1],
            "hidden": [8, 16], "dropout": [0.5]},
}


def with_overrides(spec: MethodSpec, overrides: dict) -> MethodSpec:
    spec = copy.deepcopy(spec)
    for key, val in overrides.items():
        if key.startswith("train."):
            setattr(spec.train, key.split(".", 1)[1], val)
        else:
            setattr(spec, key, val)
    return spec


def evaluate(spec: MethodSpec, ds, train_idx, test_idx, n_members: int) -> float:
    adj = make_adjacency(ds, spec.graph, seed=TUNING_SEED) if spec.model == "gnn" else None
    probs = [train_member(ds, spec, adj, train_idx, seed=50_000 + j).predict_proba(ds.X[test_idx])
             for j in range(n_members)]
    return auc(ds.y[test_idx], np.mean(probs, axis=0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tuned_config.yaml")
    ap.add_argument("--table", default="results/tuning.csv")
    ap.add_argument("--members", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(2)

    cfg = BenchmarkConfig()
    ds = make_synthetic(cfg.dataset, TUNING_SEED)
    train_idx, test_idx = stratified_split(ds.y, cfg.test_size, TUNING_SEED)
    print(f"tuning dataset seed {TUNING_SEED}: oracle AUROC {ds.truth['oracle_auc']:.3f}", flush=True)

    rows, best = [], {}
    for name, grid in GRIDS.items():
        keys = list(grid)
        top = (-1.0, None)
        for values in itertools.product(*[grid[k] for k in keys]):
            overrides = dict(zip(keys, values))
            t0 = time.time()
            score = evaluate(with_overrides(cfg.methods[name], overrides), ds, train_idx, test_idx, args.members)
            rows.append({"method": name, **overrides, "ens_auc": score})
            print(f"{name:12s} {overrides} -> AUROC {score:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if score > top[0]:
                top = (score, overrides)
        best[name] = top[1]
        print(f"==> best {name}: {top[1]} (AUROC {top[0]:.4f})", flush=True)

    # propagate: gnn variants share the gnn hyper-parameters
    for variant in ("gnn_nograph", "gnn_shuffled", "gnn_gate"):
        cfg.methods[variant] = with_overrides(cfg.methods[variant], best["gnn"])
    for name in ("flat_linear", "flat_mlp", "gnn"):
        cfg.methods[name] = with_overrides(cfg.methods[name], best[name])

    os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.table, index=False)
    with open(args.out, "w") as fh:
        yaml.safe_dump(config_to_dict(cfg), fh, sort_keys=False)
    print(f"wrote {args.out} and {args.table}")


if __name__ == "__main__":
    main()

"""Stability and recovery as a function of ensemble size (members averaged per ensemble), on synthetic datasets.

For each dataset and method, train 16 bootstrap members, then for m in {1,2,4,8} split them into 16/m DISJOINT
ensembles of m members, average their gene importances, and report the mean pairwise top-k Kuncheva stability and
the mean driver-recovery AUPRC. Resumable per (dataset, method).

  python scripts/ensemble_size_curve.py --out results/ensemble_size --datasets 4 --fixed '{"gnn": {"l2": 0.1}}'
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from omicsgraph.attribution import aggregate_ensemble, normalize_importance
from omicsgraph.benchmark import member_seed
from omicsgraph.config import default_methods
from omicsgraph.data.dataset import stratified_split
from omicsgraph.data.synthetic import SyntheticConfig, make_synthetic
from omicsgraph.pipeline import make_adjacency, train_member
from omicsgraph.stability import pairwise_stability, recovery
from omicsgraph.tuning import apply_overrides

SIZES = (1, 2, 4, 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", type=int, default=4)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--methods", nargs="+", default=["flat_linear", "flat_mlp", "gnn_nograph", "gnn"])
    ap.add_argument("--fixed", default="{}")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    csv = os.path.join(a.out, "ensemble_size.csv")
    rows = pd.read_csv(csv).to_dict("records") if os.path.exists(csv) else []
    done = {(r["dataset"], r["method"]) for r in rows}
    specs = default_methods()
    for m, ov in json.loads(a.fixed).items():
        specs[m] = apply_overrides(specs[m], ov)
    for d in range(a.datasets):
        seed = a.first_seed + d
        ds = make_synthetic(SyntheticConfig(), seed)
        tr, te = stratified_split(ds.y, 0.3, seed)
        for name in a.methods:
            if (d, name) in done:
                continue
            spec = specs[name]
            adj = make_adjacency(ds, spec.graph, seed=seed + 777) if spec.model == "gnn" else None
            imps = []
            for j in range(a.members):
                mem = train_member(ds, spec, adj, tr, seed=member_seed(seed, j))
                gi, _, _ = mem.attribute(ds.X[te], n_steps=32)
                imps.append(normalize_importance(gi))
            for m in SIZES:
                groups = [aggregate_ensemble(imps[g * m:(g + 1) * m]) for g in range(a.members // m)]
                st = pairwise_stability(groups, 20)
                rec = np.mean([recovery(v, ds.truth["driver_mask"], 20)["auprc"] for v in groups])
                rows.append({"dataset": d, "method": name, "size": m, "kuncheva": st["kuncheva_topk"],
                             "spearman": st["spearman"], "auprc": rec})
            pd.DataFrame(rows).to_csv(csv, index=False)
            print(f"[dataset {d}] {name} done", flush=True)


if __name__ == "__main__":
    main()

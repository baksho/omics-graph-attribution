"""Tuned, resumable synthetic benchmark (binary or multi-class) with optional test-time batch shift.

  python scripts/run_synthetic.py --datasets 12 --out results/synthetic_binary --shift 0.5 1 2
  python scripts/run_synthetic.py --datasets 6 --classes 3 --out results/synthetic_multiclass

Every (dataset, method) picks its hyper-parameters by 3-fold inner CV on that dataset's train rows (equal budget per
method, 1-SE rule; see omicsgraph.tuning). Rerun the same command to resume.
"""
import argparse
import dataclasses
import json
import os

import torch

from omicsgraph.benchmark import run_benchmark, significance_table, summarize
from omicsgraph.config import BenchmarkConfig, default_methods
from omicsgraph.data.synthetic import SyntheticConfig
from omicsgraph.tuning import SYNTHETIC_GRIDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", type=int, default=12)
    ap.add_argument("--classes", type=int, default=2)
    ap.add_argument("--driver-pathways", type=int, default=None)
    ap.add_argument("--graph-noise", type=float, default=0.3)
    ap.add_argument("--ensembles", type=int, default=3)
    ap.add_argument("--members", type=int, default=2)
    ap.add_argument("--shift", type=float, nargs="*", default=[])
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--fixed", default=None, help="JSON {method: {param: value}} used instead of tuning (sweeps)")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dp = a.driver_pathways or (4 if a.classes == 2 else 2 * a.classes)
    ds_cfg = SyntheticConfig(n_classes=a.classes, n_driver_pathways=dp, graph_noise=a.graph_noise)
    cfg = BenchmarkConfig(dataset=ds_cfg, n_datasets=a.datasets, n_ensembles=a.ensembles, ensemble_size=a.members,
                          top_k=20, ig_steps=32, shift_strengths=list(a.shift))
    methods = a.methods or (["flat_linear", "flat_mlp", "gnn_nograph", "gnn_shuffled", "gnn"] +
                            (["gnn_gate"] if a.classes == 2 else []))
    grids = None if (a.no_tune or a.fixed) else {m: SYNTHETIC_GRIDS[m] for m in methods}
    if a.fixed:
        from omicsgraph.tuning import apply_overrides
        for m, ov in json.loads(a.fixed).items():
            cfg.methods[m] = apply_overrides(cfg.methods[m], ov)
    df = run_benchmark(cfg, a.out, grids=grids, methods=methods)
    summary, paired = summarize(df)
    summary.to_csv(os.path.join(a.out, "summary.csv"))
    paired.to_csv(os.path.join(a.out, "paired_differences.csv"), index=False)
    significance_table(df).to_csv(os.path.join(a.out, "significance_paired.csv"), index=False)
    print("done", len(df), "rows")


if __name__ == "__main__":
    main()

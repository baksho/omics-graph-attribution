"""Graph-noise sweep: how fast does the benefit of the graph disappear as edges are rewired at random?

Hyper-parameters are FIXED (not re-tuned per cell) to the values chosen most often by the main tuned run, so the only
thing that changes across cells is the graph quality. Resumable (per noise level directory).

  python scripts/graph_noise_sweep.py --out results/graph_noise_sweep --datasets 4 \
      --fixed '{"gnn": {"l2": 0.1}, "gnn_nograph": {"l2": 0.1}, "flat_linear": {"l2": 8.0}, "flat_mlp": {"l2": 0.3}}'
"""
import argparse
import json
import os

import pandas as pd
import torch

from omicsgraph.benchmark import run_benchmark
from omicsgraph.config import BenchmarkConfig
from omicsgraph.data.synthetic import SyntheticConfig
from omicsgraph.tuning import apply_overrides


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8])
    ap.add_argument("--datasets", type=int, default=4)
    ap.add_argument("--first-seed", type=int, default=200)
    ap.add_argument("--methods", nargs="+", default=["flat_linear", "flat_mlp", "gnn_nograph", "gnn"])
    ap.add_argument("--fixed", default="{}")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for lvl in a.levels:
        cfg = BenchmarkConfig(dataset=SyntheticConfig(graph_noise=lvl), n_datasets=a.datasets, base_seed=a.first_seed,
                              n_ensembles=3, ensemble_size=2, top_k=20, ig_steps=32)
        for m, ov in json.loads(a.fixed).items():
            cfg.methods[m] = apply_overrides(cfg.methods[m], ov)
        df = run_benchmark(cfg, os.path.join(a.out, f"noise_{lvl:g}"), methods=a.methods, verbose=False)
        print(f"noise {lvl:g} done", flush=True)
    import glob
    frames = []
    for d in sorted(glob.glob(os.path.join(a.out, "noise_*"))):
        f = pd.read_csv(os.path.join(d, "per_dataset_metrics.csv"))
        f.insert(0, "graph_noise", float(os.path.basename(d).split("_")[1]))
        frames.append(f)
    allf = pd.concat(frames)
    allf.to_csv(os.path.join(a.out, "all.csv"), index=False)


if __name__ == "__main__":
    main()

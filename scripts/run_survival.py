"""Survival (Cox) benchmark on the synthetic cohort or on the real TCGA-BRCA cohort (overall survival).

  python scripts/run_survival.py --cohort synthetic --units 12 --out results/survival_synthetic
  python scripts/run_survival.py --cohort real --units 6 --out results/survival_real

Same methods, graph controls, nested inner-CV tuning (score = C-index, 1-SE rule, 5 candidates per method) and
bootstrap ensembles as the classification benchmark. Resumable per (unit, method). Significance: paired t-test over
datasets (synthetic) or Nadeau-Bengio over splits (real), Holm over metrics.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from omicsgraph.benchmark import significance_table, PAIRS
from omicsgraph.config import default_methods
from omicsgraph.data.synthetic import SyntheticConfig
from omicsgraph.real_benchmark import REAL_PAIRS, compare, load_brca_3omics
from omicsgraph.survival import (make_synthetic_survival, run_surv_method, select_surv_config, survival_split)
from omicsgraph.tuning import GRIDS, apply_overrides

METHODS = ["flat_linear", "flat_mlp", "gnn_nograph", "gnn_shuffled", "gnn"]
METRICS = ["cindex_ens", "cindex_single", "stab_single_kuncheva_topk", "stab_ens_kuncheva_topk", "rec_ens_auprc"]


def load_real(data_dir, edges):
    ds, _ = load_brca_3omics(data_dir, edges, "ppi")
    lab = pd.read_csv(os.path.join(data_dir, "labels.csv"), index_col=0)
    sv = pd.read_csv(os.path.join(data_dir, "survival.csv"), index_col=0)
    ids = sorted(lab.index.astype(str))                        # build_dataset sorts the shared sample ids
    sv = sv.loc[ids]
    time = sv["OS_MONTHS"].to_numpy(float)
    event = sv["OS_STATUS"].astype(str).str.startswith("1").to_numpy().astype(np.int64)
    ok = np.isfinite(time) & (time >= 0)
    ds.time = np.maximum(time, 0.01)                           # a few patients have 0 months
    ds.y = event
    ds.truth = None
    return ds, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["synthetic", "real"], required=True)
    ap.add_argument("--units", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ensembles", type=int, default=3)
    ap.add_argument("--members", type=int, default=2)
    ap.add_argument("--first-seed", type=int, default=3000)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--data-dir", default="data/brca_3omics")
    ap.add_argument("--string-edges", default="data/string/string_v11_edges_ge400.csv.gz")
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(os.path.join(a.out, "tuning"), exist_ok=True)
    csv = os.path.join(a.out, "per_unit_metrics.csv")
    rows = pd.read_csv(csv).to_dict("records") if os.path.exists(csv) else []
    done = {(int(r["unit"]), r["method"]) for r in rows}
    specs = default_methods()
    real = a.cohort == "real"
    if real:
        real_ds, ok = load_real(a.data_dir, a.string_edges)
        assert ok.all(), "unexpected negative follow-up time"
    for u in range(a.units):
        seed = a.first_seed + u
        ds = real_ds if real else make_synthetic_survival(SyntheticConfig(), seed, beta=a.beta)
        tr, te = survival_split(ds.y, 0.3, seed)
        for name in a.methods:
            if (u, name) in done:
                continue
            spec, tuned = specs[name], {}
            if not a.no_tune:
                k, _ = select_surv_config(ds, spec, GRIDS[name], tr, adj_seed=seed + 777,
                                          cache=os.path.join(a.out, "tuning", f"u{u}__{name}.json"))
                spec = apply_overrides(spec, GRIDS[name][k])
                tuned = {f"tuned_{key}": v for key, v in GRIDS[name][k].items()}
            out, imps = run_surv_method(ds, spec, tr, te, u, a.ensembles, a.members, k=20, ig_steps=32, adj_seed=seed + 777)
            row = {"unit": u, "dataset": u, "split": u, "method": name, "n_train": len(tr), "n_test": len(te),
                   "events_test": int(ds.y[te].sum()), **tuned, **out}
            if not real:
                row["oracle_cindex"] = ds.truth["oracle_cindex"]
            rows.append(row)
            pd.DataFrame(rows).to_csv(csv, index=False)
            os.makedirs(os.path.join(a.out, "importances"), exist_ok=True)
            np.save(os.path.join(a.out, "importances", f"u{u}__{name}.npy"), imps)
            print(f"[unit {u}] {name:13s} {tuned} C_ens={out['cindex_ens']:.3f} stab_ens={out['stab_ens_kuncheva_topk']:.3f}"
                  + (f" rec={out['rec_ens_auprc']:.3f}" if "rec_ens_auprc" in out else "") + f" [{out['seconds']:.0f}s]", flush=True)
    df = pd.DataFrame(rows)
    metrics = [m for m in METRICS if m in df.columns]
    sig = compare(df, REAL_PAIRS, metrics) if real else significance_table(df, PAIRS, metrics=metrics)
    sig.to_csv(os.path.join(a.out, "significance.csv"), index=False)
    if len(sig):
        print(sig[["comparison", "metric", "mean_diff", "p", "p_holm"]].round(3).to_string())


if __name__ == "__main__":
    main()

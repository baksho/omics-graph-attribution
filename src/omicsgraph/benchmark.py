"""Benchmark protocol: accuracy, attribution stability and driver recovery on synthetic data.

Protocol (per synthetic dataset, per method)
--------------------------------------------
1. Stratified outer split into train / test. The test rows are used only for
   metrics and for computing attributions (never for fitting, scaling or early stopping).
2. Train E x M members. Each member is a stratified bootstrap of the outer train
   set, standardised with bootstrap-only statistics and early-stopped on its own
   out-of-bag rows. Members are paired across methods (same seeds => same bootstraps).
3. Every member attributes the SAME test rows with integrated gradients.
   Gene importance = mean over test rows of sum over omics of |IG|, normalised to sum 1.
4. 'single' = the E*M individual members. 'ensemble' = E ensembles, each the mean of
   M members' importance (and mean predicted probabilities). Stability is the mean
   pairwise agreement between members (single) or between ensembles (ensemble).
5. Because the data are synthetic, recovery of the planted drivers (AUPRC,
   precision@k) is also reported, at gene level and (aggregated by mean) at pathway level.
"""
from __future__ import annotations

import copy
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from .attribution import aggregate_ensemble, normalize_importance, pathway_scores
from .config import BenchmarkConfig, config_to_dict
from .data.dataset import OmicsDataset, stratified_split
from .data.synthetic import make_synthetic
from .metrics import auc  # noqa: F401  (re-exported for backwards compatibility)
from .shift import apply_batch_shift
from .stats import holm, paired_test
from .tuning import apply_overrides, select_config
from .pipeline import make_adjacency, train_member
from .stability import pairwise_stability, recovery


def member_seed(dataset_idx: int, member_idx: int) -> int:
    return 10_000 * (dataset_idx + 1) + member_idx


def run_method(ds: OmicsDataset, name: str, cfg: BenchmarkConfig, dataset_idx: int,
               train_idx: np.ndarray, test_idx: np.ndarray) -> Tuple[dict, dict]:
    """Returns (metrics, arrays) for one method on one dataset."""
    spec = cfg.methods[name]
    E, M, k = cfg.n_ensembles, cfg.ensemble_size, cfg.top_k
    adj = make_adjacency(ds, spec.graph, seed=cfg.base_seed + dataset_idx + 777) if spec.model == "gnn" else None
    Xte, yte = ds.X[test_idx], ds.y[test_idx]

    imps, omic_shares, probs, gaps, epochs = [], [], [], [], []
    shifted = {s_: apply_batch_shift(Xte, ds.X[train_idx], s_, seed=cfg.base_seed + dataset_idx + 999)
               for s_ in cfg.shift_strengths}
    shift_probs = {s_: [] for s_ in cfg.shift_strengths}
    t0 = time.time()
    for j in range(E * M):
        member = train_member(ds, spec, adj, train_idx, seed=member_seed(dataset_idx, j))
        probs.append(member.predict_proba(Xte))
        for s_ in cfg.shift_strengths:
            shift_probs[s_].append(member.predict_proba(shifted[s_]))
        gi, om, gap = member.attribute(Xte, n_steps=cfg.ig_steps)
        imps.append(normalize_importance(gi))
        omic_shares.append(om)
        gaps.append(gap)
        epochs.append(member.best_epoch)
    elapsed = time.time() - t0

    ens_imps = [aggregate_ensemble(imps[e * M:(e + 1) * M]) for e in range(E)]
    ens_probs = [np.mean(probs[e * M:(e + 1) * M], axis=0) for e in range(E)]

    out: Dict[str, float] = {
        "auc_single": float(np.mean([auc(yte, p) for p in probs])),
        "auc_ens": float(np.mean([auc(yte, p) for p in ens_probs])),
        "bacc_ens": float(np.mean([balanced_accuracy_score(yte, p.argmax(1)) for p in ens_probs])),
        "f1macro_ens": float(np.mean([f1_score(yte, p.argmax(1), average="macro") for p in ens_probs])),
        "mean_best_epoch": float(np.mean(epochs)),
        "ig_completeness_gap": float(np.mean(gaps)),
        "seconds": elapsed,
    }
    for s_ in cfg.shift_strengths:                      # ensemble AUROC when the test batch is shifted by s_ train SDs
        sp = [np.mean(shift_probs[s_][e * M:(e + 1) * M], axis=0) for e in range(E)]
        out[f"auc_shift_{s_:g}"] = float(np.mean([auc(yte, p) for p in sp]))
    for tag, vecs in (("single", imps), ("ens", ens_imps)):
        for key, val in pairwise_stability(vecs, k).items():
            out[f"stab_{tag}_{key}"] = val

    path_names = list(ds.pathways.keys())
    has_paths = len(path_names) >= 3                     # a PPI-only graph has no pathways: skip pathway-level metrics
    if has_paths:
        path_single = [pathway_scores(v, ds.pathways) for v in imps]
        path_ens = [pathway_scores(v, ds.pathways) for v in ens_imps]
        out["pathstab_single_spearman"] = pairwise_stability(path_single, min(5, len(path_names) - 1))["spearman"]
        out["pathstab_ens_spearman"] = pairwise_stability(path_ens, min(5, len(path_names) - 1))["spearman"]

    for j, om in enumerate(np.mean(omic_shares, axis=0)):
        out[f"omic_share_{ds.omics[j]}"] = float(om)

    if ds.truth is not None:
        mask = ds.truth["driver_mask"]
        has_path = has_paths and "driver_pathways" in ds.truth
        if has_path:
            pmask = np.zeros(len(path_names), dtype=bool)
            pmask[ds.truth["driver_pathways"]] = True
        for tag, vecs, pvecs in (("single", imps, path_single if has_paths else None),
                                 ("ens", ens_imps, path_ens if has_paths else None)):
            recs = [recovery(v, mask, k) for v in vecs]
            out[f"rec_{tag}_auprc"] = float(np.mean([r["auprc"] for r in recs]))
            out[f"rec_{tag}_prec_at_k"] = float(np.mean([r["precision_at_k"] for r in recs]))
            if has_path:
                out[f"pathrec_{tag}_auprc"] = float(np.mean([recovery(p, pmask, int(pmask.sum()))["auprc"] for p in pvecs]))

    arrays = {"ens_importance": np.array(ens_imps), "single_importance": np.array(imps)}
    return out, arrays


def run_benchmark(cfg: BenchmarkConfig, out_dir: str, verbose: bool = True,
                  grids: Optional[Dict[str, List[Dict[str, float]]]] = None, tune_folds: int = 3, tune_seeds: int = 1,
                  methods: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Synthetic benchmark over independent datasets. Resumable: finished (dataset, method) rows are skipped.
    With `grids`, hyper-parameters of every (dataset, method) are chosen by inner CV on that dataset's TRAIN rows."""
    os.makedirs(out_dir, exist_ok=True)
    csv, npz = os.path.join(out_dir, "per_dataset_metrics.csv"), os.path.join(out_dir, "importances.npz")
    rows: List[dict] = pd.read_csv(csv).to_dict("records") if os.path.exists(csv) else []
    saved: Dict[str, np.ndarray] = dict(np.load(npz)) if os.path.exists(npz) else {}
    done = {(int(r["dataset"]), r["method"]) for r in rows}
    names = list(methods) if methods else list(cfg.methods)
    dataset_info: List[dict] = []
    for d in range(cfg.n_datasets):
        seed = cfg.base_seed + d
        ds = make_synthetic(cfg.dataset, seed)
        train_idx, test_idx = stratified_split(ds.y, cfg.test_size, seed)
        info = {"dataset": d, "seed": seed, "oracle_auc": ds.truth["oracle_auc"],
                "n_edges": int(len(ds.edges)), "positive_rate": float(ds.y.mean())}
        dataset_info.append(info)
        if verbose:
            print(f"[dataset {d}] oracle AUROC={info['oracle_auc']:.3f} edges={info['n_edges']} "
                  f"pos_rate={info['positive_rate']:.2f}", flush=True)
        saved[f"d{d}__driver_mask"] = ds.truth["driver_mask"]
        saved[f"d{d}__driver_pathways"] = ds.truth["driver_pathways"]
        for name in names:
            if (d, name) in done:
                continue
            run_cfg, chosen = cfg, {}
            if grids is not None:
                grid = grids[name]
                k, table = select_config(ds, cfg.methods[name], grid, train_idx, adj_seed=seed + 777, n_folds=tune_folds,
                                         n_seeds=tune_seeds, seed0=50_000 + 1000 * d,
                                         cache=os.path.join(out_dir, "tuning", f"d{d}__{name}.json"))
                chosen = {f"tuned_{key}": val for key, val in grid[k].items()}
                run_cfg = copy.copy(cfg)
                run_cfg.methods = {**cfg.methods, name: apply_overrides(cfg.methods[name], grid[k])}
            metrics, arrays = run_method(ds, name, run_cfg, d, train_idx, test_idx)
            rows.append({"dataset": d, "method": name, **chosen, **metrics})
            saved[f"d{d}__{name}__ens_importance"] = arrays["ens_importance"]
            saved[f"d{d}__{name}__single_importance"] = arrays["single_importance"]
            pd.DataFrame(rows).to_csv(csv, index=False)
            np.savez_compressed(npz, **saved)
            if verbose:
                print(f"  {name:13s} {chosen} auc_ens={metrics['auc_ens']:.3f} "
                      f"stab_ens(kuncheva)={metrics['stab_ens_kuncheva_topk']:.3f} "
                      f"rec_ens_auprc={metrics['rec_ens_auprc']:.3f} [{metrics['seconds']:.0f}s]", flush=True)
    df = pd.DataFrame(rows)
    with open(os.path.join(out_dir, "run_info.json"), "w") as fh:
        json.dump({"config": config_to_dict(cfg), "datasets": dataset_info, "tuning_grids": grids,
                   "tune_folds": tune_folds, "tune_seeds": tune_seeds}, fh, indent=2, default=float)
    return df


PAIRS = [
    ("gnn", "gnn_shuffled", "graph vs node-shuffled graph"),
    ("gnn", "gnn_nograph", "graph vs no graph"),
    ("gnn", "flat_linear", "GNN vs linear"),
    ("gnn", "flat_mlp", "GNN vs MLP"),
    ("gnn_gate", "gnn", "gene gate + L1 vs plain GNN"),
]
PAIR_METRICS = ["auc_ens", "stab_single_kuncheva_topk", "stab_ens_kuncheva_topk", "rec_single_auprc", "rec_ens_auprc"]


def summarize(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(mean/std across datasets per method, paired differences between selected methods)."""
    metric_cols = [c for c in df.columns if c not in ("dataset", "method")]
    order = list(dict.fromkeys(df["method"]))
    g = df.groupby("method")[metric_cols]
    summary = pd.concat({"mean": g.mean(), "std": g.std(ddof=1)}, axis=1).loc[order]
    prow = []
    for a, b, label in PAIRS:
        if a not in order or b not in order:
            continue
        da = df[df.method == a].set_index("dataset")
        db = df[df.method == b].set_index("dataset")
        for m in PAIR_METRICS:
            diff = (da[m] - db[m]).dropna()
            prow.append({"comparison": label, "a": a, "b": b, "metric": m,
                         "mean_diff": diff.mean(),
                         "std_diff": diff.std(ddof=1) if len(diff) > 1 else float("nan"),
                         "a_wins": int((diff > 0).sum()), "n": int(len(diff))})
    return summary, pd.DataFrame(prow)


def significance_table(df: pd.DataFrame, pairs=None, alpha: float = 0.05, metrics=None) -> pd.DataFrame:
    """Paired t-test (+CI, Wilcoxon) of every comparison over INDEPENDENT datasets, Holm-adjusted over the metrics
    of a comparison. Shift metrics (auc_shift_*) are included when present."""
    pairs = PAIRS if pairs is None else pairs
    if metrics is None:
        metrics = PAIR_METRICS + [c for c in df.columns if c.startswith("auc_shift_")]
    out = []
    for a, b, label in pairs:
        if a not in set(df.method) or b not in set(df.method):
            continue
        da, db = df[df.method == a].set_index("dataset"), df[df.method == b].set_index("dataset")
        common = da.index.intersection(db.index)
        if len(common) < 2:
            continue
        block, pv = [], {}
        for m in metrics:
            if m not in da.columns or da.loc[common, m].isna().any() or db.loc[common, m].isna().any():
                continue
            r = paired_test(da.loc[common, m].values, db.loc[common, m].values, alpha)
            block.append({"comparison": label, "a": a, "b": b, "metric": m, **r.as_dict()})
            pv[m] = r.p
        adj = holm(pv) if pv else {}
        for row in block:
            row["p_holm"] = adj[row["metric"]]
        out += block
    return pd.DataFrame(out)

"""Repeated-split benchmark on a real cohort, with Nadeau-Bengio corrected significance tests.

Protocol: R random stratified train/test splits (different seeds) of the SAME cohort. For every split each method
is trained exactly as in the synthetic benchmark (E x M bootstrap members, paired seeds across methods, attribution on
the held-out rows). Per-split metrics are compared pairwise with the Nadeau-Bengio test (see `stats.py`) and
Holm-adjusted across the metrics of one comparison family.

Real data has no planted truth. If `proxy_genes` is given (e.g. the PAM50 genes) gene-level recovery against that list
is reported; it is a plausibility check, NOT ground truth (the labels are defined by those genes).
"""
from __future__ import annotations

import copy
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .benchmark import run_method
from .config import BenchmarkConfig
from .data.dataset import OmicsDataset, stratified_split
from .data.loaders import build_dataset, read_gmt, read_table
from .stats import PairedResult, holm, nadeau_bengio
from .tuning import apply_overrides, select_config

REAL_PAIRS = [
    ("gnn", "gnn_shuffled", "graph vs node-shuffled graph"),
    ("gnn", "gnn_nograph", "graph vs no graph"),
    ("gnn", "flat_linear", "GNN vs linear"),
    ("gnn", "flat_mlp", "GNN vs MLP"),
]
REAL_METRICS = ["auc_ens", "bacc_ens", "f1macro_ens", "stab_single_kuncheva_topk", "stab_ens_kuncheva_topk",
                "rec_ens_auprc"]


from .tuning import GRIDS

REAL_GRIDS: Dict[str, List[Dict[str, float]]] = {k: v for k, v in GRIDS.items() if k != "gnn_gate"}


def load_brca_cbio(data_dir: str, pathway_clique_max: int = 30, min_pathway_genes: int = 5,
                   proxy_genes: Optional[Sequence[str]] = None) -> Tuple[OmicsDataset, dict]:
    """Cohort written by scripts/prepare_brca_cbioportal.py: mRNA + copy number, PAM50 labels, Reactome graph."""
    om = {"mrna": read_table(os.path.join(data_dir, "mrna.csv.gz")), "cna": read_table(os.path.join(data_dir, "cna.csv.gz"))}
    lab = pd.read_csv(os.path.join(data_dir, "labels.csv"), index_col=0)["label"]
    paths = read_gmt(os.path.join(data_dir, "reactome.gmt"))
    ds, rep = build_dataset(om, lab, pathways=paths, graph="pathway", gene_policy="intersection",
                            require_pathway=True, min_pathway_genes=min_pathway_genes,
                            pathway_clique_max=pathway_clique_max)
    if proxy_genes is not None:
        mask = np.isin(np.array(ds.genes), [g.upper() for g in proxy_genes])
        ds.truth = {"driver_mask": mask}
        rep["n_proxy_genes_in_cohort"] = int(mask.sum())
    return ds, rep


def load_brca_3omics(data_dir: str, edges_path: Optional[str] = None, graph: str = "ppi",
                     gmt_path: Optional[str] = None, pathway_clique_max: int = 30,
                     proxy_genes: Optional[Sequence[str]] = None) -> Tuple[OmicsDataset, dict]:
    """Cohort written by scripts/prepare_brca_datahub.py (mRNA + copy number + promoter methylation, PAM50 labels).
    graph='ppi': STRING edges from `edges_path` (scripts/prepare_string.py); graph='pathway': Reactome clique expansion."""
    om = {k: read_table(os.path.join(data_dir, f"{k}.csv.gz")) for k in ("mrna", "cna", "methylation")}
    lab = pd.read_csv(os.path.join(data_dir, "labels.csv"), index_col=0)["label"]
    if graph == "ppi":
        from .data.loaders import read_edge_list
        edges = read_edge_list(edges_path, col_a="a", col_b="b", score_col="score")
        ds, rep = build_dataset(om, lab, edges=edges, graph="ppi")
    elif graph == "pathway":
        ds, rep = build_dataset(om, lab, pathways=read_gmt(gmt_path), graph="pathway", pathway_clique_max=pathway_clique_max)
    else:
        raise ValueError("graph must be 'ppi' or 'pathway'")
    if proxy_genes is not None:
        ds.truth = {"driver_mask": np.isin(np.array(ds.genes), [g.upper() for g in proxy_genes])}
        rep["n_proxy_genes_in_cohort"] = int(ds.truth["driver_mask"].sum())
    return ds, rep


def run_repeated_splits(ds: OmicsDataset, cfg: BenchmarkConfig, out_dir: str, n_splits: int,
                        methods: Optional[Sequence[str]] = None, verbose: bool = True,
                        grids: Optional[Dict[str, List[Dict[str, float]]]] = None,
                        tune_folds: int = 3, tune_seeds: int = 1) -> pd.DataFrame:
    """Resumable: finished (split, method) rows in out_dir/per_split_metrics.csv are skipped.
    With `grids`, each (split, method) first selects its hyper-parameters by inner CV on the split's TRAIN rows."""
    os.makedirs(os.path.join(out_dir, "importances"), exist_ok=True)
    csv = os.path.join(out_dir, "per_split_metrics.csv")
    rows: List[dict] = pd.read_csv(csv).to_dict("records") if os.path.exists(csv) else []
    done = {(int(r["split"]), r["method"]) for r in rows}
    names = list(methods) if methods else list(cfg.methods)
    for r in range(n_splits):
        train_idx, test_idx = stratified_split(ds.y, cfg.test_size, cfg.base_seed + r)
        for name in names:
            if (r, name) in done:
                continue
            run_cfg, chosen = cfg, {}
            if grids is not None:
                grid = grids[name]
                k, table = select_config(ds, cfg.methods[name], grid, train_idx, adj_seed=cfg.base_seed + r + 777,
                                         n_folds=tune_folds, n_seeds=tune_seeds, seed0=50_000 + 1000 * r,
                                         cache=os.path.join(out_dir, "tuning", f"split{r}__{name}.json"))
                chosen = {f"tuned_{key}": val for key, val in grid[k].items()}
                run_cfg = copy.copy(cfg)
                run_cfg.methods = {**cfg.methods, name: apply_overrides(cfg.methods[name], grid[k])}
                if verbose:
                    print(f"[split {r}] {name:13s} tuned -> {grid[k]}  (inner AUROC "
                          f"{[round(v, 3) for v in table.mean_auc]})", flush=True)
            metrics, arrays = run_method(ds, name, run_cfg, r, train_idx, test_idx)
            rows.append({"split": r, "method": name, "n_train": len(train_idx), "n_test": len(test_idx),
                         **chosen, **metrics})
            np.save(os.path.join(out_dir, "importances", f"split{r}__{name}.npy"), arrays["ens_importance"])
            pd.DataFrame(rows).to_csv(csv, index=False)
            if verbose:
                print(f"[split {r}] {name:13s} auc_ens={metrics['auc_ens']:.3f} bacc={metrics['bacc_ens']:.3f} "
                      f"stab_ens={metrics['stab_ens_kuncheva_topk']:.3f} [{metrics['seconds']:.0f}s]", flush=True)
    return pd.DataFrame(rows)


def compare(df: pd.DataFrame, pairs=REAL_PAIRS, metrics: Sequence[str] = REAL_METRICS,
            alpha: float = 0.05) -> pd.DataFrame:
    """Nadeau-Bengio test per (comparison, metric); Holm adjustment across the metrics of each comparison."""
    out = []
    for a, b, label in pairs:
        da, db = df[df.method == a].set_index("split"), df[df.method == b].set_index("split")
        common = da.index.intersection(db.index)
        if len(common) < 2:
            continue
        n_train, n_test = int(da.loc[common[0], "n_train"]), int(da.loc[common[0], "n_test"])
        block, pvals = [], {}
        for m in metrics:
            if m not in da.columns or da[m].isna().any() or db[m].isna().any():
                continue
            res: PairedResult = nadeau_bengio(da.loc[common, m].values, db.loc[common, m].values, n_train, n_test, alpha)
            block.append({"comparison": label, "a": a, "b": b, "metric": m, **res.as_dict()})
            pvals[m] = res.p
        adj = holm(pvals) if pvals else {}
        for row in block:
            row["p_holm"] = adj[row["metric"]]
        out += block
    return pd.DataFrame(out)


def summarize_methods(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c not in ("split", "method", "n_train", "n_test")]
    order = list(dict.fromkeys(df["method"]))
    g = df.groupby("method")[cols]
    return pd.concat({"mean": g.mean(), "std": g.std(ddof=1)}, axis=1).loc[order]


def save_summary(df: pd.DataFrame, out_dir: str) -> None:
    summarize_methods(df).to_csv(os.path.join(out_dir, "summary_by_method.csv"))
    compare(df).to_csv(os.path.join(out_dir, "significance_nadeau_bengio.csv"), index=False)

"""Command line interface:  omicsgraph {demo,benchmark,real}"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

import numpy as np
import pandas as pd
import torch


def _benchmark(cfg, out: str, verbose: bool = True) -> pd.DataFrame:
    from .benchmark import run_benchmark, summarize
    from .report import fig_importance_maps_all, fig_summary, markdown_tables
    df = run_benchmark(cfg, out, verbose=verbose)
    summary, paired = summarize(df)
    summary.to_csv(os.path.join(out, "summary.csv"))
    paired.to_csv(os.path.join(out, "paired_differences.csv"), index=False)
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write(markdown_tables(summary, paired, cfg.n_datasets))
    fig_summary(df, os.path.join(out, "fig_summary.png"))
    shown = [m for m in ("flat_linear", "gnn_shuffled", "gnn") if m in cfg.methods]
    fig_importance_maps_all(os.path.join(out, "importances.npz"), shown, os.path.join(out, "importance_maps"))
    if verbose:
        print("\n" + markdown_tables(summary, paired, cfg.n_datasets))
    return df


def cmd_benchmark(args) -> None:
    from .config import BenchmarkConfig, load_config
    cfg = load_config(args.config) if args.config else BenchmarkConfig()
    if args.datasets is not None:
        cfg.n_datasets = args.datasets
    _benchmark(cfg, args.out)


def cmd_demo(args) -> None:
    """One synthetic dataset, three methods, small ensembles: a ~2 minute end-to-end check."""
    from .config import BenchmarkConfig
    cfg = BenchmarkConfig(n_datasets=1, n_ensembles=3, ensemble_size=3)
    cfg.methods = {k: v for k, v in cfg.methods.items() if k in ("flat_linear", "gnn_shuffled", "gnn")}
    _benchmark(cfg, args.out)


def cmd_real(args) -> None:
    """Train graph-GNN ensembles on your own cohort and write ranked genes / pathways."""
    from .attribution import aggregate_ensemble, normalize_importance, pathway_scores
    from .benchmark import auc, member_seed
    from .config import MethodSpec
    from .data.dataset import stratified_split
    from .data.graph import graph_summary
    from .data.loaders import build_dataset, read_edge_list, read_gmt, read_table
    from .pipeline import make_adjacency, train_member
    from .stability import pairwise_stability
    from .train import TrainConfig

    omics = {}
    for item in args.omics:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit("--omics expects name=path")
        omics[name] = read_table(path)
    lab = read_table(args.labels)
    labels = lab[args.label_col] if args.label_col in lab.columns else lab.iloc[:, 0]
    edges = read_edge_list(args.edges, score_col=args.score_col, min_score=args.min_score) if args.edges else None
    paths = read_gmt(args.gmt) if args.gmt else None
    graph = args.graph or ("both" if edges is not None and paths else "ppi" if edges is not None else "pathway")
    ds, report = build_dataset(omics, labels, edges=edges, pathways=paths, graph=graph,
                               max_genes=args.max_genes, min_pathway_genes=args.min_pathway_genes)
    print(json.dumps(report, indent=2), flush=True)
    print("graph:", graph_summary(ds.n_genes, ds.edges), flush=True)

    spec = MethodSpec(model="gnn", graph="observed", hidden=args.hidden, dropout=0.5,
                      train=TrainConfig(lr=2e-3, weight_decay=0.0, l2=1e-2))
    train_idx, test_idx = stratified_split(ds.y, args.test_size, args.seed)
    adj = make_adjacency(ds, "observed", args.seed)
    imps, probs = [], []
    for j in range(args.ensembles * args.members):
        m = train_member(ds, spec, adj, train_idx, seed=member_seed(args.seed, j))
        probs.append(m.predict_proba(ds.X[test_idx]))
        gi, _, _ = m.attribute(ds.X[test_idx], n_steps=32)
        imps.append(normalize_importance(gi))
        print(f"member {j + 1}/{args.ensembles * args.members} done", flush=True)
    M = args.members
    ens = [aggregate_ensemble(imps[e * M:(e + 1) * M]) for e in range(args.ensembles)]
    ens_probs = [np.mean(probs[e * M:(e + 1) * M], axis=0) for e in range(args.ensembles)]
    result = {"test_auroc_per_ensemble": [auc(ds.y[test_idx], p) for p in ens_probs]}
    k = min(args.top_k, ds.n_genes - 1)
    if args.ensembles >= 2:
        result["stability_between_ensembles"] = pairwise_stability(ens, k)
    os.makedirs(args.out, exist_ok=True)
    final = aggregate_ensemble(ens)
    pd.DataFrame({"gene": ds.genes, "importance": final,
                  "rank": (-final).argsort().argsort() + 1}).sort_values("rank").to_csv(
        os.path.join(args.out, "gene_importance.csv"), index=False)
    if ds.pathways:
        ps = pathway_scores(final, ds.pathways)
        pd.DataFrame({"pathway": list(ds.pathways), "mean_gene_importance": ps}).sort_values(
            "mean_gene_importance", ascending=False).to_csv(os.path.join(args.out, "pathway_importance.csv"), index=False)
    with open(os.path.join(args.out, "real_run.json"), "w") as fh:
        json.dump({"report": report, "result": result}, fh, indent=2, default=float)
    print(json.dumps(result, indent=2))


def main(argv: Optional[List[str]] = None) -> None:
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    ap = argparse.ArgumentParser(prog="omicsgraph")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("benchmark", help="full synthetic benchmark (stability + recovery)")
    p.add_argument("--config", default=None, help="YAML config (default: built-in)")
    p.add_argument("--out", default="results")
    p.add_argument("--datasets", type=int, default=None, help="override number of synthetic datasets")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("demo", help="small end-to-end run (~minutes)")
    p.add_argument("--out", default="results_demo")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("real", help="run on your own cohort")
    p.add_argument("--omics", nargs="+", required=True, help="name=path (samples x genes), one per layer")
    p.add_argument("--labels", required=True)
    p.add_argument("--label-col", default="label")
    p.add_argument("--edges", default=None, help="PPI edge list (STRING-style)")
    p.add_argument("--score-col", default=None)
    p.add_argument("--min-score", type=float, default=None)
    p.add_argument("--gmt", default=None, help="pathway GMT (Reactome, MSigDB, ...)")
    p.add_argument("--graph", choices=["ppi", "pathway", "both"], default=None)
    p.add_argument("--max-genes", type=int, default=2000)
    p.add_argument("--min-pathway-genes", type=int, default=5)
    p.add_argument("--hidden", type=int, default=8)
    p.add_argument("--ensembles", type=int, default=3)
    p.add_argument("--members", type=int, default=4)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results_real")
    p.set_defaults(func=cmd_real)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])

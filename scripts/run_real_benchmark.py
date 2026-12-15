"""Run the repeated-split benchmark on the TCGA-BRCA (cBioPortal) cohort. Resumable: rerun to continue.

  python scripts/run_real_benchmark.py --data-dir data/brca_3omics --out results/real_brca_string \
      --splits 5 --ensembles 3 --members 2 --methods flat_linear flat_mlp gnn_nograph gnn_shuffled gnn
"""
import argparse
import json
import os
import time

import torch

from omicsgraph.config import BenchmarkConfig, default_methods
from omicsgraph.real_benchmark import REAL_GRIDS, load_brca_3omics, run_repeated_splits, save_summary

PAM50 = ("ACTR3B ANLN BAG1 BCL2 BIRC5 BLVRA CCNB1 CCNE1 CDC20 CDC6 CDH3 CENPF CEP55 CXXC5 EGFR ERBB2 ESR1 EXO1 FGFR4 "
         "FOXA1 FOXC1 GPR160 GRB7 KIF2C KRT14 KRT17 KRT5 MAPT MDM2 MELK MIA MKI67 MLPH MMP11 MYBL2 NAT1 NDC80 NUF2 "
         "ORC6 PGR PHGDH PTTG1 RRM2 SFRP1 SLC39A6 TMEM45B TYMS UBE2C UBE2T").split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/brca_3omics")
    ap.add_argument("--graph", default="ppi", choices=["ppi", "pathway"])
    ap.add_argument("--string-edges", default="data/string/string_v11_edges_ge400.csv.gz")
    ap.add_argument("--gmt", default="data/brca_cbio/reactome.gmt")
    ap.add_argument("--no-tune", action="store_true", help="skip inner-CV tuning (use the default hyper-parameters)")
    ap.add_argument("--out", default="results/real_brca")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--ensembles", type=int, default=3)
    ap.add_argument("--members", type=int, default=2)
    ap.add_argument("--methods", nargs="+", default=["flat_linear", "flat_mlp", "gnn_nograph", "gnn_shuffled", "gnn"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--time-budget", type=float, default=None, help="seconds; stop starting new (split, method) after this")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    ds, rep = load_brca_3omics(args.data_dir, args.string_edges, args.graph, args.gmt, proxy_genes=PAM50)
    os.makedirs(args.out, exist_ok=True)
    print(f"cohort: X{ds.X.shape} classes={dict(zip(*__import__('numpy').unique(ds.y, return_counts=True)))} "
          f"edges={len(ds.edges)} proxy genes={rep.get('n_proxy_genes_in_cohort')}", flush=True)
    cfg = BenchmarkConfig(n_ensembles=args.ensembles, ensemble_size=args.members, top_k=20, ig_steps=32)
    json.dump({"args": vars(args), "report": {k: (v if isinstance(v, (int, float, str, list, dict)) else str(v))
                                              for k, v in rep.items()}}, open(os.path.join(args.out, "run_info.json"), "w"),
              indent=2, default=str)
    df = run_repeated_splits(ds, cfg, args.out, args.splits, args.methods, grids=None if args.no_tune else REAL_GRIDS)
    save_summary(df, args.out)
    print("done:", len(df), "rows")


if __name__ == "__main__":
    main()

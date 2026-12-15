"""Regenerate every figure from the result folders (skips what has not been run).

  python scripts/make_figures.py --results results --figs docs/figures
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from omicsgraph import report as R
from omicsgraph.benchmark import significance_table

PAPER_METRICS = ["auc_ens", "stab_ens_kuncheva_topk", "rec_ens_auprc"]


def _forest(sig, path, title, extra=()):
    if not len(sig):
        return
    sig = sig[sig.metric.isin(list(PAPER_METRICS) + list(extra))]
    if len(sig):
        R.fig_forest(sig, path, title=title)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figs", default="docs/figures")
    ap.add_argument("--real-data", default="data/brca_3omics")
    ap.add_argument("--string-edges", default="data/string/string_v11_edges_ge400.csv.gz")
    a = ap.parse_args()
    os.makedirs(a.figs, exist_ok=True)
    P = lambda *x: os.path.join(a.results, *x)
    F = lambda n: os.path.join(a.figs, n)
    syn_sig = real_sig = None

    # ---- synthetic, binary ---------------------------------------------------------------
    d = P("synthetic_binary")
    if os.path.exists(os.path.join(d, "per_dataset_metrics.csv")):
        df = pd.read_csv(os.path.join(d, "per_dataset_metrics.csv"))
        n = df.dataset.nunique()
        R.fig_summary(df, F("synthetic_summary.png"), unit="synthetic datasets",
                      suptitle=f"Synthetic cohort, binary label ({n} datasets, hyper-parameters tuned by inner CV)")
        if True:
            syn_sig = significance_table(df)
            syn_sig.to_csv(os.path.join(d, "significance_paired.csv"), index=False)
            _forest(syn_sig, F("synthetic_paired_differences.png"), f"Synthetic cohort: paired differences a - b, 95% CI ({n} datasets)")
        if any(c.startswith("auc_shift_") for c in df.columns):
            R.fig_shift(df, F("synthetic_shift.png"), "Synthetic cohort: robustness to a test-time batch shift")
        if glob.glob(os.path.join(d, "tuning", "*.json")):
            R.fig_tuning(os.path.join(d, "tuning"), F("synthetic_tuning.png"))
        if os.path.exists(os.path.join(d, "importances.npz")):
            R.fig_importance_maps_all(os.path.join(d, "importances.npz"),
                                      [m for m in R.METHOD_ORDER if m in set(df.method)], os.path.join(a.figs, "importance_maps_synthetic_binary"))

    # ---- synthetic, multi-class -------------------------------------------------------------
    d = P("synthetic_multiclass")
    if os.path.exists(os.path.join(d, "per_dataset_metrics.csv")):
        df = pd.read_csv(os.path.join(d, "per_dataset_metrics.csv"))
        R.fig_summary(df, F("multiclass_summary.png"), panels=R.REAL_PANELS, unit="synthetic datasets",
                      suptitle=f"Synthetic cohort, 3 classes ({df.dataset.nunique()} datasets)")
        if True:
            mc_sig = significance_table(df)
            mc_sig.to_csv(os.path.join(d, "significance_paired.csv"), index=False)
            _forest(mc_sig, F("multiclass_paired_differences.png"),
                    "Synthetic 3-class cohort: paired differences a - b, 95% CI", extra=("bacc_ens",))
        if os.path.exists(os.path.join(d, "importances.npz")):
            R.fig_importance_maps_all(os.path.join(d, "importances.npz"),
                                      [m for m in R.METHOD_ORDER if m in set(df.method)], os.path.join(a.figs, "importance_maps_synthetic_multiclass"))

    # ---- survival ------------------------------------------------------------------------------
    d = P("survival_synthetic")
    f = os.path.join(d, "per_unit_metrics.csv")
    if os.path.exists(f):
        df = pd.read_csv(f)
        R.fig_summary(df, F("survival_synthetic_summary.png"), panels=R.SURV_PANELS, unit="synthetic datasets",
                      suptitle=f"Synthetic cohort, Cox survival ({df.dataset.nunique()} datasets, tuned by inner-CV C-index)")
        sv = significance_table(df, metrics=["cindex_ens", "cindex_single", "stab_single_kuncheva_topk",
                                             "stab_ens_kuncheva_topk", "rec_ens_auprc"])
        sv.to_csv(os.path.join(d, "significance.csv"), index=False)
        _forest(sv, F("survival_synthetic_paired_differences.png"), "Synthetic survival: paired differences a - b, 95% CI",
                extra=("cindex_ens",))
        npz, meths = {}, [m for m in R.METHOD_ORDER if m in set(df.method)]
        from omicsgraph.data.synthetic import SyntheticConfig
        from omicsgraph.survival import make_synthetic_survival
        for u in sorted(df.unit.unique()):
            t = make_synthetic_survival(SyntheticConfig(), 3000 + int(u)).truth
            npz[f"d{u}__driver_mask"] = t["driver_mask"]
            for m in meths:
                npz[f"d{u}__{m}__ens_importance"] = np.load(os.path.join(d, "importances", f"u{u}__{m}.npy"))
        np.savez(os.path.join(d, "importances.npz"), **npz)
        R.fig_importance_maps_all(os.path.join(d, "importances.npz"), meths, os.path.join(a.figs, "importance_maps_survival_synthetic"))
    d = P("survival_real")
    f = os.path.join(d, "per_unit_metrics.csv")
    if os.path.exists(f):
        from omicsgraph.real_benchmark import compare as _cmp
        df = pd.read_csv(f)
        R.fig_summary(df, F("survival_real_summary.png"), panels=[p_ for p_ in R.SURV_PANELS if p_[0] != "rec_ens_auprc"],
                      unit="outer splits", suptitle=f"TCGA-BRCA overall survival, Cox ({df.unit.nunique()} splits, {int(df.events_test.iloc[0])} test events/split)")
        sv = _cmp(df, metrics=["cindex_ens", "cindex_single", "stab_single_kuncheva_topk", "stab_ens_kuncheva_topk"])
        sv.to_csv(os.path.join(d, "significance.csv"), index=False)
        _forest(sv, F("survival_real_paired_differences.png"), "TCGA-BRCA survival: paired differences a - b, 95% CI, Nadeau-Bengio",
                extra=("cindex_ens",))

    # ---- sweep, ensemble size ---------------------------------------------------------------
    f = P("graph_noise_sweep", "all.csv")
    if os.path.exists(f):
        R.fig_sweep(pd.read_csv(f), F("graph_noise_sweep.png"))
    f = P("ensemble_size", "ensemble_size.csv")
    if os.path.exists(f):
        R.fig_ensize(pd.read_csv(f), F("ensemble_size.png"))

    # ---- real cohort ------------------------------------------------------------------------------
    d = P("real_brca_string")
    if os.path.exists(os.path.join(d, "per_split_metrics.csv")):
        from omicsgraph.real_benchmark import compare, load_brca_3omics
        df = pd.read_csv(os.path.join(d, "per_split_metrics.csv"))
        n = df.split.nunique()
        R.fig_summary(df, F("real_summary.png"), panels=R.REAL_PANELS, unit="outer splits",
                      suptitle=f"TCGA-BRCA, 3 omics, STRING graph ({n} outer splits, tuned by inner CV)")
        real_sig = compare(df)
        real_sig.to_csv(os.path.join(d, "significance_nadeau_bengio.csv"), index=False)
        _forest(real_sig, F("real_paired_differences.png"), f"TCGA-BRCA: paired differences a - b, 95% CI, Nadeau-Bengio ({n} splits)",
                extra=("bacc_ens",))
        if glob.glob(os.path.join(d, "tuning", "*.json")):
            R.fig_tuning(os.path.join(d, "tuning"), F("real_tuning.png"), "TCGA-BRCA inner-CV tuning: mean validation AUROC per candidate")
        from omicsgraph.real_benchmark import load_brca_3omics
        ds, _ = load_brca_3omics(a.real_data, a.string_edges, "ppi", proxy_genes=(
            "ACTR3B ANLN BAG1 BCL2 BIRC5 BLVRA CCNB1 CCNE1 CDC20 CDC6 CDH3 CENPF CEP55 CXXC5 EGFR ERBB2 ESR1 EXO1 FGFR4 FOXA1 FOXC1 "
            "GPR160 GRB7 KIF2C KRT14 KRT17 KRT5 MAPT MDM2 MELK MIA MKI67 MLPH MMP11 MYBL2 NAT1 NDC80 NUF2 ORC6 PGR PHGDH PTTG1 RRM2 "
            "SFRP1 SLC39A6 TMEM45B TYMS UBE2C UBE2T").split())
        imp = {}
        for m in R.METHOD_ORDER:
            fs = sorted(glob.glob(os.path.join(d, "importances", f"split*__{m}.npy")))
            if fs:
                imp[m] = np.concatenate([np.load(x) for x in fs])
        if "gnn" in imp:
            R.fig_real_top_genes(imp, ds.genes, ds.truth["driver_mask"], F("real_top_genes.png"))

    if syn_sig is not None and real_sig is not None:
        R.fig_headline(syn_sig, real_sig, F("headline.png"))
    print("figures in", a.figs, sorted(os.listdir(a.figs)))


if __name__ == "__main__":
    main()

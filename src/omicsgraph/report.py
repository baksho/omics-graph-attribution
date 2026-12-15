"""Tables (markdown) and figures for benchmark results."""
from __future__ import annotations

import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Fixed categorical order (one colour per method, never re-cycled).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#666666"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

# Every figure: serif text (Liberation Serif = Times metrics, DejaVu Serif fallback), centred titles.
SERIF = {"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
         "mathtext.fontset": "stix", "axes.titlelocation": "center", "figure.titleweight": "normal",
         "axes.unicode_minus": False}
matplotlib.rcParams.update(SERIF)

METHOD_ORDER = ["flat_linear", "flat_mlp", "gnn_nograph", "gnn_shuffled", "gnn", "gnn_gate"]


def method_color(name: str) -> str:
    i = METHOD_ORDER.index(name) if name in METHOD_ORDER else len(METHOD_ORDER) + (hash(name) % 2)
    return COLORS[i % len(COLORS)]


PANELS = [
    ("auc_ens", "Test AUROC (ensemble)"),
    ("stab_single_kuncheva_topk", "Top-k stability, single models\n(Kuncheva, 0 = chance)"),
    ("stab_ens_kuncheva_topk", "Top-k stability, ensembles\n(Kuncheva, 0 = chance)"),
    ("rec_ens_auprc", "Driver-gene recovery\n(AUPRC, ensemble)"),
]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_summary(df: pd.DataFrame, path: str, panels=None, unit: str = "synthetic datasets",
                suptitle: str = "") -> None:
    panels = panels or PANELS
    methods = list(dict.fromkeys(df["method"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 0.55 * len(methods) + 2.1), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (col, title) in zip(axes, panels):
        for i, m in enumerate(methods):
            v = df.loc[df.method == m, col].to_numpy(float)
            y = len(methods) - 1 - i
            c = method_color(m)
            ax.scatter(v, np.full_like(v, y), s=16, color=c, alpha=0.35, linewidths=0, zorder=2)
            ax.errorbar(v.mean(), y, xerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", ms=7, color=c,
                        ecolor=c, elinewidth=1.5, capsize=0, mec="white", mew=1.5, zorder=3)
        ax.set_title(title, fontsize=10, color=INK, loc="center")
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods[::-1], fontsize=9, color=INK)
        _style(ax)
    fig.text(0.5, 0.01, f"Dots: individual {unit}. Marker and bar: mean ± SD across {unit}.",
             fontsize=8, color=MUTED, ha="center")
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, color=INK, x=0.5, ha="center")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95 if suptitle else 1))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def fig_importance_maps(npz_path: str, methods: List[str], path: str, dataset: int = 0) -> None:
    """Gene importance of every independent ensemble for ONE dataset (rows = ensembles, columns = genes)."""
    z = np.load(npz_path)
    mask = z[f"d{dataset}__driver_mask"]
    order = np.concatenate([np.flatnonzero(mask), np.flatnonzero(~mask)])
    fig, axes = plt.subplots(len(methods), 1, figsize=(11, 1.05 * len(methods) + 1.2), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        imp = z[f"d{dataset}__{m}__ens_importance"][:, order]
        imp = imp / imp.max(axis=1, keepdims=True)
        ax.imshow(imp, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.axvline(mask.sum() - 0.5, color=INK, lw=1.2)
        ax.set_yticks(range(imp.shape[0]))
        ax.set_yticklabels([f"ens {e + 1}" for e in range(imp.shape[0])], fontsize=7, color=MUTED)
        ax.set_ylabel(m, rotation=0, ha="right", va="center", fontsize=9, color=INK, labelpad=8)
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
    axes[-1].set_xlabel("genes: planted drivers (left of the line), then all other genes", fontsize=9, color=MUTED)
    axes[-1].set_xticks([])
    fig.suptitle(f"Gene importance per independent ensemble (dataset {dataset}; each row scaled to its maximum)",
                 fontsize=10, color=INK, x=0.5, ha="center")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def fig_importance_maps_all(npz_path: str, methods: List[str], out_dir: str) -> List[str]:
    """One importance-map figure per dataset in the archive; returns the written paths."""
    os.makedirs(out_dir, exist_ok=True)
    keys = np.load(npz_path).files
    n = 1 + max(int(k.split("__")[0][1:]) for k in keys if k.startswith("d") and k.endswith("driver_mask"))
    paths = []
    for d in range(n):
        p = os.path.join(out_dir, f"fig_importance_maps_dataset{d}.png")
        fig_importance_maps(npz_path, methods, p, dataset=d)
        paths.append(p)
    return paths


def fig_sweep(df: pd.DataFrame, path: str, x: str = "graph_noise",
              metrics=(("auc_ens", "Test AUROC (ensemble)"),
                       ("stab_ens_kuncheva_topk", "Top-k stability, ensembles\n(Kuncheva, 0 = chance)"),
                       ("rec_ens_auprc", "Driver-gene recovery\n(AUPRC, ensemble)")),
              xlabel: str = "fraction of graph edges rewired at random (graph noise)") -> None:
    """Metric versus graph noise, one line per method; band = +-1 standard error over datasets."""
    methods = [m for m in METHOD_ORDER if m in set(df["method"])] + [m for m in dict.fromkeys(df["method"]) if m not in METHOD_ORDER]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.8))
    axes = np.atleast_1d(axes)
    for ax, (col, title) in zip(axes, metrics):
        for m in methods:
            g = df[df.method == m].groupby(x)[col]
            mean, se = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
            c = method_color(m)
            ax.plot(mean.index, mean.values, "-o", color=c, lw=1.8, ms=5, mec="white", mew=1.0, label=m, zorder=3)
            if np.isfinite(se.values).any():
                ax.fill_between(mean.index, mean - se.fillna(0), mean + se.fillna(0), color=c, alpha=0.15, lw=0)
        ax.set_title(title, fontsize=10, color=INK, loc="center")
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
        _style(ax)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=len(l))
    fig.text(0.5, 0.005, "Band: +-1 SE over datasets (between-dataset spread, not paired). Methods that ignore the graph are flat by construction.",
             fontsize=8, color=MUTED, ha="center")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


METRIC_LABEL = {"auc_ens": "Test AUROC", "bacc_ens": "Balanced accuracy", "f1macro_ens": "Macro-F1",
                "stab_single_kuncheva_topk": "Stability, single\n(Kuncheva@20)", "stab_ens_kuncheva_topk": "Stability, ensembles\n(Kuncheva@20)",
                "rec_ens_auprc": "Recovery AUPRC", "cindex_ens": "C-index (ensemble)", "cindex_single": "C-index (single)"}

SURV_PANELS = [
    ("cindex_ens", "Test C-index (ensemble)"),
    ("stab_single_kuncheva_topk", "Top-k stability, single models\n(Kuncheva, 0 = chance)"),
    ("stab_ens_kuncheva_topk", "Top-k stability, ensembles\n(Kuncheva, 0 = chance)"),
    ("rec_ens_auprc", "Driver-gene recovery\n(AUPRC, ensemble)"),
]


def fig_forest(res: pd.DataFrame, path: str, title: str = "Paired differences (a - b) with 95% CI") -> None:
    """Forest plot of paired differences. `res` has comparison, metric, mean_diff, ci_low, ci_high, p_holm."""
    metrics = list(dict.fromkeys(res["metric"]))
    comps = list(dict.fromkeys(res["comparison"]))
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 0.55 * len(comps) + 1.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        for i, c in enumerate(comps):
            r = res[(res.comparison == c) & (res.metric == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = len(comps) - 1 - i
            sig = ("p_holm" in r and r["p_holm"] < 0.05)
            col = "#257de0" if sig else MUTED
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.scatter([r["mean_diff"]], [y], s=42, color=col, edgecolors="white", linewidths=1.2, zorder=3)
            if "p_holm" in r:
                ax.annotate(f"p={r['p_holm']:.3f}", (r["ci_high"], y), xytext=(4, 0), textcoords="offset points",
                            fontsize=7, color=MUTED, va="center")
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_title(METRIC_LABEL.get(m, m), fontsize=9, color=INK, loc="center")
        ax.set_yticks(range(len(comps)))
        ax.set_yticklabels(comps[::-1], fontsize=8, color=INK)
        _style(ax)
    fig.suptitle(title, fontsize=10, color=INK, x=0.5, ha="center")
    fig.text(0.5, 0.01, "Blue: Holm-adjusted p < 0.05. Grey: not significant.", fontsize=8, color=MUTED, ha="center")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def _fmt(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}" if np.isfinite(std) else f"{mean:.3f}"


def markdown_tables(summary: pd.DataFrame, paired: pd.DataFrame, n_datasets: int) -> str:
    cols = [("auc_single", "AUROC single"), ("auc_ens", "AUROC ens."),
            ("stab_single_kuncheva_topk", "Stab. single"), ("stab_ens_kuncheva_topk", "Stab. ens."),
            ("stab_ens_spearman", "Spearman ens."), ("rec_single_auprc", "AUPRC single"),
            ("rec_ens_auprc", "AUPRC ens."), ("pathrec_ens_auprc", "Pathway AUPRC ens.")]
    lines = [f"Mean ± SD over {n_datasets} synthetic datasets.", "",
             "| method | " + " | ".join(c[1] for c in cols) + " |",
             "|---|" + "---|" * len(cols)]
    for m in summary.index:
        lines.append(f"| {m} | " + " | ".join(_fmt(summary.loc[m, ("mean", c)], summary.loc[m, ("std", c)])
                                               for c, _ in cols) + " |")
    lines += ["", "Paired differences (a - b), mean ± SD over datasets, and number of datasets where a > b:", "",
              "| comparison | metric | a - b | a wins |", "|---|---|---|---|"]
    for _, r in paired.iterrows():
        lines.append(f"| {r['comparison']} | {r['metric']} | {_fmt(r['mean_diff'], r['std_diff'])} | {r['a_wins']}/{r['n']} |")
    return "\n".join(lines) + "\n"


REAL_PANELS = [
    ("auc_ens", "Test AUROC (OvR macro)"),
    ("bacc_ens", "Balanced accuracy"),
    ("stab_single_kuncheva_topk", "Top-k stability, single models\n(Kuncheva, 0 = chance)"),
    ("stab_ens_kuncheva_topk", "Top-k stability, ensembles\n(Kuncheva, 0 = chance)"),
    ("rec_ens_auprc", "Recovery of PAM50 genes\n(AUPRC, plausibility only)"),
]


def fig_shift(df: pd.DataFrame, path: str, suptitle: str = "Robustness to a test-time batch shift") -> None:
    """AUROC versus shift strength (training SDs per feature), one line per method; band = +-1 SE over datasets."""
    cols = sorted([c for c in df.columns if c.startswith("auc_shift_")], key=lambda c: float(c.split("_")[-1]))
    xs = [float(c.split("_")[-1]) for c in cols]
    if "auc_shift_0" not in df.columns:
        cols, xs = ["auc_ens"] + cols, [0.0] + xs
    methods = [m for m in METHOD_ORDER if m in set(df.method)]
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for m in methods:
        sub = df[df.method == m]
        mean = np.array([sub[c].mean() for c in cols])
        se = np.array([sub[c].std(ddof=1) / np.sqrt(len(sub)) if len(sub) > 1 else 0.0 for c in cols])
        c_ = method_color(m)
        ax.plot(xs, mean, "-o", color=c_, lw=1.8, ms=5, mec="white", mew=1.0, label=m, zorder=3)
        ax.fill_between(xs, mean - se, mean + se, color=c_, alpha=0.15, lw=0)
    ax.set_xlabel("shift strength (per-feature offset in training SDs)", fontsize=9, color=MUTED)
    ax.set_ylabel("test AUROC (ensemble)", fontsize=9, color=MUTED)
    ax.set_title(suptitle, fontsize=10, color=INK, loc="center")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def fig_tuning(tuning_dir: str, path: str, title: str = "Inner-CV tuning: mean validation AUROC per candidate") -> None:
    """Per method: mean inner AUROC (+-1 SE over outer units) of every candidate; ring = most often chosen."""
    import glob
    import json
    by_method: Dict[str, List[dict]] = {}
    for f in sorted(glob.glob(os.path.join(tuning_dir, "*.json"))):
        method = os.path.basename(f).split("__", 1)[1][:-5]
        by_method.setdefault(method, []).append(json.load(open(f)))
    methods = [m for m in METHOD_ORDER if m in by_method]
    fig, axes = plt.subplots(1, len(methods), figsize=(2.9 * len(methods), 3.4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        blobs = by_method[m]
        K = len(blobs[0]["table"]["mean_auc"])
        M = np.array([b["table"]["mean_auc"] for b in blobs])             # (units, K)
        labels = ["=".join([k, f"{v:g}"]) for k, v in json.loads(blobs[0]["table"]["overrides"][0]).items()]
        names = [", ".join(f"{k}={v:g}" for k, v in json.loads(o).items()) for o in blobs[0]["table"]["overrides"]]
        chosen = np.bincount([b["chosen"] for b in blobs], minlength=K)
        mean = M.mean(0)
        se = M.std(0, ddof=1) / np.sqrt(len(M)) if len(M) > 1 else np.zeros(K)
        c_ = method_color(m)
        ax.errorbar(range(K), mean, yerr=se, fmt="-o", color=c_, ms=6, mec="white", mew=1.2, lw=1.6, capsize=0)
        for k in range(K):
            ax.annotate(f"chosen {chosen[k]}x", (k, mean[k]), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=7, color=MUTED)
        ax.set_xticks(range(K))
        ax.set_xticklabels([n.replace(", ", "\n") for n in names], fontsize=8, color=INK)
        ax.set_title(m, fontsize=10, color=INK, loc="center")
        _style(ax)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    axes[0].set_ylabel("inner-CV AUROC", fontsize=9, color=MUTED)
    fig.suptitle(title, fontsize=10, color=INK, x=0.5, ha="center")
    fig.text(0.5, 0.005, "Candidates ordered from least to most regularised (the 1-SE rule moves right when within one SE).",
             fontsize=8, color=MUTED, ha="center")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def fig_ensize(df: pd.DataFrame, path: str, suptitle: str = "Attribution stability grows with ensemble size") -> None:
    """df: dataset, method, size, kuncheva. Mean +- 1 SE over datasets."""
    methods = [m for m in METHOD_ORDER if m in set(df.method)]
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for m in methods:
        g = df[df.method == m].groupby("size")["kuncheva"]
        mean, se = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
        c_ = method_color(m)
        ax.plot(mean.index, mean.values, "-o", color=c_, lw=1.8, ms=5, mec="white", mew=1.0, label=m, zorder=3)
        ax.fill_between(mean.index, mean - se.fillna(0), mean + se.fillna(0), color=c_, alpha=0.15, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(df["size"].unique()))
    ax.set_xticklabels([str(int(v)) for v in sorted(df["size"].unique())])
    ax.set_xlabel("members averaged per ensemble", fontsize=9, color=MUTED)
    ax.set_ylabel("top-20 stability between ensembles\n(Kuncheva, 0 = chance)", fontsize=9, color=MUTED)
    ax.set_title(suptitle, fontsize=10, color=INK, loc="center")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def fig_real_top_genes(imp: Dict[str, np.ndarray], genes: List[str], proxy_mask: np.ndarray, path: str,
                       top: int = 25, rank_by: str = "gnn",
                       title: str = "Top genes by integrated-gradients importance (TCGA-BRCA)") -> None:
    """imp: method -> (units, G) importances (rows sum to 1). Columns = top genes of `rank_by`; * marks PAM50 genes."""
    methods = [m for m in METHOD_ORDER if m in imp]
    mean = {m: imp[m].mean(0) for m in methods}
    idx = np.argsort(-mean[rank_by])[:top]
    mat = np.array([mean[m][idx] / mean[m][idx].max() for m in methods])
    fig, ax = plt.subplots(figsize=(0.42 * top + 2.6, 0.5 * len(methods) + 2.2))
    ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=9, color=INK)
    ax.set_xticks(range(top))
    ax.set_xticklabels([genes[i] + ("*" if proxy_mask[i] else "") for i in idx], rotation=60, ha="right", fontsize=8, color=INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=10, color=INK, loc="center")
    fig.text(0.5, 0.01, f"Columns: top {top} genes of {rank_by}; each row scaled to its maximum within these genes; * = PAM50 gene.",
             fontsize=8, color=MUTED, ha="center")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


HEADLINE_COMPARISONS = ["graph vs node-shuffled graph", "graph vs no graph", "GNN vs linear", "GNN vs MLP"]
HEADLINE_METRICS = [("auc_ens", "Test AUROC"), ("stab_ens_kuncheva_topk", "Ensemble stability (Kuncheva)"),
                    ("rec_ens_auprc", "Driver / PAM50 recovery (AUPRC)")]


def fig_headline(syn: pd.DataFrame, real: pd.DataFrame, path: str,
                 title: str = "Key paired differences with 95% CI: synthetic cohort vs real TCGA-BRCA cohort") -> None:
    """Two tables from significance_table / compare. Solid = Holm p < 0.05, hollow = not significant."""
    fig, axes = plt.subplots(1, len(HEADLINE_METRICS), figsize=(11.5, 3.6), sharey=True)
    for ax, (m, mt) in zip(axes, HEADLINE_METRICS):
        for k, (res, col, off, lab) in enumerate(((syn, COLORS[0], 0.13, "synthetic"), (real, COLORS[1], -0.13, "real"))):
            for i, c in enumerate(HEADLINE_COMPARISONS):
                r = res[(res.comparison == c) & (res.metric == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = len(HEADLINE_COMPARISONS) - 1 - i + off
                ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=col, lw=2, solid_capstyle="round")
                sig = r["p_holm"] < 0.05
                ax.scatter([r["mean_diff"]], [y], s=46, facecolor=col if sig else "white", edgecolors=col, linewidths=1.6,
                           zorder=3, label=lab if i == 0 else None)
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_title(mt, fontsize=10, color=INK, loc="center")
        ax.set_yticks(range(len(HEADLINE_COMPARISONS)))
        ax.set_yticklabels(HEADLINE_COMPARISONS[::-1], fontsize=9, color=INK)
        _style(ax)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=8, frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.99))
    fig.suptitle(title, fontsize=11, color=INK, x=0.5, ha="center")
    fig.text(0.5, 0.01, "Filled marker: Holm-adjusted p < 0.05. Hollow: not significant. Real cohort: Nadeau-Bengio test over splits.",
             fontsize=8, color=MUTED, ha="center")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)

"""Draws docs/figures/architecture.png (schematic of the model and the evaluation protocol)."""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "serif"
INK, MUTED = "#222222", "#666666"
C = {"data": "#dbe9f7", "model": "#e3f1de", "ctrl": "#fbeacb", "attr": "#efe0f5", "eval": "#fde0dd", "proto": "#eeeeee"}


def box(ax, x, y, w, h, title, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=INK, lw=1.0))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=11, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.85, "\n".join(lines), ha="center", va="top", fontsize=8.6, color=INK, linespacing=1.45)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, lw=1.3, color=INK))


def main(path="docs/figures/architecture.png"):
    fig, ax = plt.subplots(figsize=(17, 8.6))
    ax.set_xlim(0, 17); ax.set_ylim(0.4, 8.4); ax.axis("off")
    ax.set_title("Architecture: from omics and a gene graph to measured attribution quality", fontsize=14, color=INK, loc="center", pad=8)

    box(ax, 0.2, 3.9, 3.3, 3.9, "1  Inputs",
        ["Omics tensor X: N x G genes x C layers",
         "(mRNA, copy number, methylation)", "",
         "Gene graph A over the same G genes",
         "real: STRING v11, score >= 400",
         "synthetic: generated PPI-like graph", "",
         "Labels: class (binary / 3 / 5 classes)",
         "or survival time + event"], C["data"])
    box(ax, 4.1, 3.9, 3.9, 3.9, "2  OmicsGNN (gnn)",
        ["per-gene embedding  Linear(C -> h)", "",
         "2 x  h <- GELU( W_self h + W_nb  A_hat h )",
         "A_hat = D^-1/2 (A + I) D^-1/2", "",
         "per-gene readout  (G x h x K)", "",
         "class scores  /  Cox log-risk", "",
         "pure PyTorch, sparse custom backward"], C["model"])
    box(ax, 8.6, 3.9, 3.7, 3.9, "3  Same-budget baselines",
        ["flat_linear: ridge logistic", "flat_mlp: one hidden layer", "",
         "gnn_nograph: A_hat = I (no graph)", "gnn_shuffled: same graph, nodes permuted",
         "gnn_gate: L1 gene gate", "",
         "graph benefit counts only if the", "real graph beats BOTH controls"], C["ctrl"])
    box(ax, 12.9, 3.9, 3.9, 3.9, "4  Ensembles + attribution",
        ["E = 3 ensembles x M = 2 bootstrap members", "(early stopping on out-of-bag rows)", "",
         "Integrated gradients per member:", "zero baseline, 32 steps, margin of", "the predicted class (log-risk for Cox)", "",
         "mean over members -> gene importance", "vector per ensemble"], C["attr"])
    for x0, x1 in [(3.5, 4.1), (8.0, 8.6), (12.3, 12.9)]:
        arrow(ax, x0, 5.85, x1, 5.85)

    box(ax, 0.2, 0.7, 8.0, 2.6, "5  Evaluation protocol",
        ["Outer split: 70/30 stratified (real: 10 or 6 splits; synthetic: 24 / 8 / 12 independent datasets)",
         "Inner tuning on TRAIN rows only: 3-fold CV, 5 candidates per method (hidden, dropout, l2, lr)",
         "1-SE rule: most regularised candidate within one standard error of the best",
         "Test rows are never used for fitting, scaling, early stopping or tuning",
         "Significance: paired t (datasets) / Nadeau-Bengio (repeated splits), Holm-adjusted"], C["proto"])
    box(ax, 8.8, 0.7, 8.0, 2.6, "6  What is measured",
        ["Predictive: AUROC, balanced accuracy, macro-F1, C-index",
         "Stability: Spearman and Kuncheva@20 between independent ensembles",
         "Recovery: AUPRC of importance vs planted drivers (synthetic)",
         "or vs 11 known PAM50 genes (real, plausibility only)",
         "Extras: batch-shift test, graph-noise sweep, ensemble-size curve"], C["eval"])
    arrow(ax, 14.85, 3.9, 14.85, 3.3)
    arrow(ax, 8.2, 2.0, 8.8, 2.0)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("docs/figures", exist_ok=True)
    main(*sys.argv[1:])

# Real cohort results: TCGA-BRCA

689 patients, 1000 genes, mRNA + copy number + promoter methylation (cBioPortal PanCancer Atlas), STRING v11.0 score >= 400 graph. 10 random stratified 70/30 outer splits
(classification, PAM50, 5 classes) and 6 splits (overall survival, 85 deaths). Tuning as in the synthetic cohort (the gate model is not run on the real cohort).
Splits overlap, so tests use the Nadeau-Bengio corrected resampled t-test (9 degrees of freedom), Holm-adjusted over the metrics of each comparison.

**Reading guide.** AUROC is at ceiling because PAM50 is a function of expression. The real STRING graph beats the shuffled graph only on recovery of the 11 PAM50 genes among the 1000 selected (a plausibility check, not ground truth). Survival C-index is 0.57-0.60 for every method; the survival comparison has almost no power.
Figures: `figures/real_*.png`, `survival_real_*.png`.

## Real cohort: TCGA-BRCA, STRING graph (10 outer splits)

| method | AUROC (ens.) | bal. acc. | macro-F1 | stab. single | stab. ens. | recovery AUPRC |
|---|---|---|---|---|---|---|
| flat_linear | 0.961 ± 0.008 | 0.687 ± 0.031 | 0.700 ± 0.035 | 0.074 ± 0.040 | 0.116 ± 0.061 | 0.072 ± 0.027 |
| flat_mlp | 0.962 ± 0.009 | 0.672 ± 0.036 | 0.701 ± 0.041 | 0.466 ± 0.067 | 0.626 ± 0.076 | 0.120 ± 0.046 |
| gnn_nograph | 0.980 ± 0.004 | 0.655 ± 0.031 | 0.688 ± 0.040 | 0.305 ± 0.081 | 0.488 ± 0.109 | 0.299 ± 0.103 |
| gnn_shuffled | 0.980 ± 0.004 | 0.753 ± 0.023 | 0.788 ± 0.027 | 0.355 ± 0.057 | 0.468 ± 0.104 | 0.100 ± 0.055 |
| gnn | 0.980 ± 0.004 | 0.765 ± 0.027 | 0.798 ± 0.029 | 0.411 ± 0.049 | 0.617 ± 0.072 | 0.405 ± 0.052 |

Nadeau-Bengio corrected paired t-test over splits, Holm-adjusted over the metrics of each comparison:

| comparison | metric | a − b | 95% CI | p | Holm p |
|---|---|---|---|---|---|
| graph vs node-shuffled graph | AUROC (ens.) | +0.000 | [-0.002, +0.003] | 0.933 | 1.000 |
| graph vs node-shuffled graph | bal. acc. | +0.012 | [-0.021, +0.045] | 0.440 | 1.000 |
| graph vs node-shuffled graph | macro-F1 | +0.010 | [-0.020, +0.041] | 0.464 | 1.000 |
| graph vs node-shuffled graph | stab. ens. | +0.150 | [-0.056, +0.355] | 0.133 | 0.667 |
| graph vs node-shuffled graph | recovery AUPRC | +0.304 | [+0.215, +0.393] | 0.000 | 0.000 |
| graph vs no graph | AUROC (ens.) | +0.001 | [-0.006, +0.007] | 0.819 | 0.819 |
| graph vs no graph | bal. acc. | +0.110 | [+0.033, +0.187] | 0.010 | 0.062 |
| graph vs no graph | macro-F1 | +0.111 | [+0.024, +0.197] | 0.018 | 0.088 |
| graph vs no graph | stab. ens. | +0.129 | [-0.056, +0.315] | 0.149 | 0.480 |
| graph vs no graph | recovery AUPRC | +0.106 | [-0.125, +0.337] | 0.327 | 0.654 |
| GNN vs linear | AUROC (ens.) | +0.019 | [+0.007, +0.031] | 0.005 | 0.014 |
| GNN vs linear | bal. acc. | +0.077 | [+0.022, +0.133] | 0.012 | 0.014 |
| GNN vs linear | macro-F1 | +0.098 | [+0.035, +0.162] | 0.007 | 0.014 |
| GNN vs linear | stab. ens. | +0.502 | [+0.336, +0.668] | 0.000 | 0.000 |
| GNN vs linear | recovery AUPRC | +0.332 | [+0.238, +0.426] | 0.000 | 0.000 |
| GNN vs MLP | AUROC (ens.) | +0.019 | [+0.003, +0.034] | 0.021 | 0.107 |
| GNN vs MLP | bal. acc. | +0.093 | [+0.007, +0.179] | 0.037 | 0.149 |
| GNN vs MLP | macro-F1 | +0.097 | [+0.006, +0.189] | 0.040 | 0.149 |
| GNN vs MLP | stab. ens. | -0.009 | [-0.213, +0.196] | 0.927 | 0.927 |
| GNN vs MLP | recovery AUPRC | +0.284 | [+0.198, +0.371] | 0.000 | 0.000 |

## Real cohort: TCGA-BRCA overall survival (Cox) (6 splits)

| method | C-index (ens.) | C-index (single) | stab. single | stab. ens. |
|---|---|---|---|---|
| flat_linear | 0.570 ± 0.041 | 0.562 ± 0.032 | 0.035 ± 0.011 | 0.065 ± 0.040 |
| flat_mlp | 0.576 ± 0.044 | 0.558 ± 0.029 | 0.019 ± 0.012 | 0.022 ± 0.028 |
| gnn_nograph | 0.567 ± 0.025 | 0.559 ± 0.023 | 0.022 ± 0.012 | 0.028 ± 0.038 |
| gnn_shuffled | 0.596 ± 0.021 | 0.586 ± 0.017 | 0.083 ± 0.030 | 0.127 ± 0.051 |
| gnn | 0.575 ± 0.018 | 0.571 ± 0.015 | 0.100 ± 0.033 | 0.150 ± 0.069 |

Nadeau-Bengio, Holm over metrics:

| comparison | metric | a − b | 95% CI | p | Holm p |
|---|---|---|---|---|---|
| graph vs node-shuffled graph | C-index (ens.) | -0.021 | [-0.069, +0.027] | 0.307 | 1.000 |
| graph vs node-shuffled graph | C-index (single) | -0.015 | [-0.062, +0.032] | 0.452 | 1.000 |
| graph vs node-shuffled graph | stab. single | +0.017 | [-0.036, +0.070] | 0.444 | 1.000 |
| graph vs node-shuffled graph | stab. ens. | +0.023 | [-0.044, +0.089] | 0.420 | 1.000 |
| graph vs no graph | C-index (ens.) | +0.008 | [-0.053, +0.068] | 0.761 | 1.000 |
| graph vs no graph | C-index (single) | +0.012 | [-0.044, +0.067] | 0.615 | 1.000 |
| graph vs no graph | stab. single | +0.079 | [+0.023, +0.135] | 0.015 | 0.060 |
| graph vs no graph | stab. ens. | +0.122 | [+0.014, +0.230] | 0.033 | 0.100 |
| GNN vs linear | C-index (ens.) | +0.005 | [-0.086, +0.097] | 0.885 | 1.000 |
| GNN vs linear | C-index (single) | +0.009 | [-0.057, +0.075] | 0.751 | 1.000 |
| GNN vs linear | stab. single | +0.066 | [+0.006, +0.125] | 0.036 | 0.143 |
| GNN vs linear | stab. ens. | +0.085 | [-0.052, +0.222] | 0.171 | 0.512 |
| GNN vs MLP | C-index (ens.) | -0.001 | [-0.068, +0.066] | 0.963 | 1.000 |
| GNN vs MLP | C-index (single) | +0.013 | [-0.042, +0.068] | 0.569 | 1.000 |
| GNN vs MLP | stab. single | +0.081 | [+0.001, +0.161] | 0.049 | 0.195 |
| GNN vs MLP | stab. ens. | +0.128 | [-0.039, +0.294] | 0.106 | 0.318 |

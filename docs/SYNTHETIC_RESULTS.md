# Synthetic cohort results

Binary: 24 independent datasets; 3-class: 8; Cox survival: 12. Every dataset: 70/30 stratified split, nested 3-fold inner-CV tuning on the
training rows (5 candidates per method over hidden size, dropout, l2 and learning rate; 1-SE rule), then 3 ensembles x 2 bootstrap members.
Paired t-tests over datasets, Holm-adjusted over the metrics of each comparison; p-values are not adjusted across tables.
Figures: `figures/synthetic_*.png`, `multiclass_*.png`, `survival_synthetic_*.png`, `importance_maps_*` (one per dataset), `graph_noise_sweep.png`, `ensemble_size.png`.

**Reading guide.** Real graph vs no graph and vs shuffled graph: significant on stability and recovery (binary). GNN vs linear: significant. GNN vs MLP: not distinguishable.
The earlier l2-only tuning (12 datasets, `results/_v2_l2only`) said the GNN did *not* beat the MLP on AUROC and recovery; wider tuning of hidden size, dropout and learning rate changed that, which is a sensitivity of the conclusion to the tuning budget, not a settled fact.
The distribution-shift columns are blind to constant offsets for the linear model (see METHODOLOGY).

## Synthetic cohort, binary label (24 datasets)

| method | AUROC (ens.) | bal. acc. | stab. single | stab. ens. | recovery AUPRC | AUROC, shift 0.5 SD | AUROC, shift 1 SD | AUROC, shift 2 SD |
|---|---|---|---|---|---|---|---|---|
| flat_linear | 0.734 ± 0.037 | 0.669 ± 0.024 | 0.160 ± 0.073 | 0.281 ± 0.102 | 0.297 ± 0.087 | 0.734 ± 0.037 | 0.734 ± 0.037 | 0.734 ± 0.038 |
| flat_mlp | 0.747 ± 0.038 | 0.678 ± 0.029 | 0.346 ± 0.053 | 0.533 ± 0.082 | 0.402 ± 0.092 | 0.747 ± 0.038 | 0.747 ± 0.038 | 0.747 ± 0.038 |
| gnn_nograph | 0.720 ± 0.050 | 0.647 ± 0.057 | 0.135 ± 0.080 | 0.238 ± 0.125 | 0.285 ± 0.102 | 0.714 ± 0.051 | 0.707 ± 0.051 | 0.695 ± 0.053 |
| gnn_shuffled | 0.736 ± 0.050 | 0.664 ± 0.049 | 0.191 ± 0.086 | 0.355 ± 0.141 | 0.318 ± 0.097 | 0.734 ± 0.051 | 0.731 ± 0.052 | 0.725 ± 0.053 |
| gnn | 0.758 ± 0.041 | 0.682 ± 0.045 | 0.300 ± 0.094 | 0.481 ± 0.117 | 0.382 ± 0.095 | 0.757 ± 0.040 | 0.755 ± 0.040 | 0.750 ± 0.040 |
| gnn_gate | 0.698 ± 0.047 | 0.607 ± 0.059 | 0.104 ± 0.047 | 0.200 ± 0.083 | 0.264 ± 0.064 | 0.696 ± 0.045 | 0.694 ± 0.044 | 0.688 ± 0.041 |

Paired t-test over datasets, Holm-adjusted over the metrics of each comparison:

| comparison | metric | a − b | 95% CI | p | Holm p |
|---|---|---|---|---|---|
| graph vs node-shuffled graph | AUROC (ens.) | +0.023 | [+0.004, +0.041] | 0.019 | 0.075 |
| graph vs node-shuffled graph | stab. single | +0.109 | [+0.064, +0.153] | 0.000 | 0.000 |
| graph vs node-shuffled graph | stab. ens. | +0.126 | [+0.060, +0.191] | 0.001 | 0.004 |
| graph vs node-shuffled graph | recovery AUPRC | +0.064 | [+0.017, +0.111] | 0.009 | 0.046 |
| graph vs node-shuffled graph | AUROC, shift 0.5 SD | +0.023 | [+0.004, +0.043] | 0.021 | 0.075 |
| graph vs node-shuffled graph | AUROC, shift 1 SD | +0.024 | [+0.003, +0.045] | 0.027 | 0.075 |
| graph vs node-shuffled graph | AUROC, shift 2 SD | +0.025 | [+0.002, +0.048] | 0.032 | 0.075 |
| graph vs no graph | AUROC (ens.) | +0.038 | [+0.021, +0.056] | 0.000 | 0.000 |
| graph vs no graph | stab. single | +0.165 | [+0.124, +0.205] | 0.000 | 0.000 |
| graph vs no graph | stab. ens. | +0.243 | [+0.180, +0.305] | 0.000 | 0.000 |
| graph vs no graph | recovery AUPRC | +0.097 | [+0.062, +0.132] | 0.000 | 0.000 |
| graph vs no graph | AUROC, shift 0.5 SD | +0.043 | [+0.025, +0.061] | 0.000 | 0.000 |
| graph vs no graph | AUROC, shift 1 SD | +0.048 | [+0.029, +0.068] | 0.000 | 0.000 |
| graph vs no graph | AUROC, shift 2 SD | +0.055 | [+0.034, +0.076] | 0.000 | 0.000 |
| GNN vs linear | AUROC (ens.) | +0.024 | [+0.010, +0.037] | 0.001 | 0.005 |
| GNN vs linear | stab. single | +0.139 | [+0.098, +0.181] | 0.000 | 0.000 |
| GNN vs linear | stab. ens. | +0.200 | [+0.147, +0.252] | 0.000 | 0.000 |
| GNN vs linear | recovery AUPRC | +0.085 | [+0.047, +0.123] | 0.000 | 0.001 |
| GNN vs linear | AUROC, shift 0.5 SD | +0.023 | [+0.010, +0.036] | 0.002 | 0.005 |
| GNN vs linear | AUROC, shift 1 SD | +0.021 | [+0.007, +0.034] | 0.004 | 0.009 |
| GNN vs linear | AUROC, shift 2 SD | +0.016 | [+0.002, +0.030] | 0.027 | 0.027 |
| GNN vs MLP | AUROC (ens.) | +0.011 | [-0.002, +0.024] | 0.103 | 0.619 |
| GNN vs MLP | stab. single | -0.046 | [-0.083, -0.010] | 0.015 | 0.121 |
| GNN vs MLP | stab. ens. | -0.052 | [-0.104, +0.000] | 0.051 | 0.355 |
| GNN vs MLP | recovery AUPRC | -0.020 | [-0.054, +0.014] | 0.234 | 0.937 |
| GNN vs MLP | AUROC, shift 0.5 SD | +0.010 | [-0.003, +0.023] | 0.130 | 0.651 |
| GNN vs MLP | AUROC, shift 1 SD | +0.008 | [-0.005, +0.021] | 0.237 | 0.937 |
| GNN vs MLP | AUROC, shift 2 SD | +0.003 | [-0.010, +0.017] | 0.609 | 0.937 |
| gene gate + L1 vs plain GNN | AUROC (ens.) | -0.060 | [-0.083, -0.037] | 0.000 | 0.000 |
| gene gate + L1 vs plain GNN | stab. single | -0.195 | [-0.233, -0.158] | 0.000 | 0.000 |
| gene gate + L1 vs plain GNN | stab. ens. | -0.281 | [-0.329, -0.232] | 0.000 | 0.000 |
| gene gate + L1 vs plain GNN | recovery AUPRC | -0.118 | [-0.148, -0.088] | 0.000 | 0.000 |
| gene gate + L1 vs plain GNN | AUROC, shift 0.5 SD | -0.061 | [-0.084, -0.038] | 0.000 | 0.000 |
| gene gate + L1 vs plain GNN | AUROC, shift 1 SD | -0.061 | [-0.084, -0.038] | 0.000 | 0.000 |
| gene gate + L1 vs plain GNN | AUROC, shift 2 SD | -0.062 | [-0.085, -0.039] | 0.000 | 0.000 |

## Synthetic cohort, 3 classes (8 datasets)

| method | AUROC (ens.) | bal. acc. | stab. single | stab. ens. | recovery AUPRC | AUROC, shift 0.5 SD | AUROC, shift 1 SD | AUROC, shift 2 SD |
|---|---|---|---|---|---|---|---|---|
| flat_linear | 0.734 ± 0.027 | 0.539 ± 0.033 | 0.157 ± 0.084 | 0.261 ± 0.117 | 0.311 ± 0.063 | 0.734 ± 0.027 | 0.734 ± 0.027 | 0.732 ± 0.027 |
| flat_mlp | 0.750 ± 0.015 | 0.554 ± 0.024 | 0.298 ± 0.065 | 0.467 ± 0.065 | 0.406 ± 0.050 | 0.748 ± 0.014 | 0.746 ± 0.013 | 0.738 ± 0.016 |
| gnn_nograph | 0.732 ± 0.027 | 0.505 ± 0.072 | 0.123 ± 0.091 | 0.237 ± 0.188 | 0.297 ± 0.098 | 0.730 ± 0.026 | 0.726 ± 0.026 | 0.715 ± 0.026 |
| gnn_shuffled | 0.733 ± 0.044 | 0.528 ± 0.064 | 0.142 ± 0.063 | 0.265 ± 0.142 | 0.326 ± 0.079 | 0.733 ± 0.045 | 0.730 ± 0.043 | 0.718 ± 0.040 |
| gnn | 0.753 ± 0.043 | 0.561 ± 0.052 | 0.228 ± 0.093 | 0.382 ± 0.150 | 0.370 ± 0.051 | 0.751 ± 0.043 | 0.746 ± 0.042 | 0.732 ± 0.039 |

Paired t-test over datasets, Holm-adjusted over the metrics of each comparison:

| comparison | metric | a − b | 95% CI | p | Holm p |
|---|---|---|---|---|---|
| graph vs node-shuffled graph | AUROC (ens.) | +0.020 | [+0.012, +0.027] | 0.000 | 0.003 |
| graph vs node-shuffled graph | stab. single | +0.086 | [+0.051, +0.122] | 0.001 | 0.005 |
| graph vs node-shuffled graph | stab. ens. | +0.116 | [-0.004, +0.236] | 0.056 | 0.056 |
| graph vs node-shuffled graph | recovery AUPRC | +0.044 | [+0.011, +0.078] | 0.017 | 0.049 |
| graph vs node-shuffled graph | AUROC, shift 0.5 SD | +0.018 | [+0.010, +0.027] | 0.001 | 0.007 |
| graph vs node-shuffled graph | AUROC, shift 1 SD | +0.017 | [+0.008, +0.025] | 0.002 | 0.009 |
| graph vs node-shuffled graph | AUROC, shift 2 SD | +0.013 | [+0.003, +0.023] | 0.016 | 0.049 |
| graph vs no graph | AUROC (ens.) | +0.021 | [-0.021, +0.063] | 0.273 | 1.000 |
| graph vs no graph | stab. single | +0.105 | [-0.002, +0.212] | 0.054 | 0.379 |
| graph vs no graph | stab. ens. | +0.145 | [-0.057, +0.346] | 0.134 | 0.668 |
| graph vs no graph | recovery AUPRC | +0.073 | [-0.022, +0.169] | 0.111 | 0.668 |
| graph vs no graph | AUROC, shift 0.5 SD | +0.021 | [-0.020, +0.062] | 0.270 | 1.000 |
| graph vs no graph | AUROC, shift 1 SD | +0.020 | [-0.021, +0.061] | 0.284 | 1.000 |
| graph vs no graph | AUROC, shift 2 SD | +0.017 | [-0.021, +0.054] | 0.334 | 1.000 |
| GNN vs linear | AUROC (ens.) | +0.018 | [-0.012, +0.049] | 0.198 | 0.790 |
| GNN vs linear | stab. single | +0.071 | [-0.030, +0.173] | 0.140 | 0.731 |
| GNN vs linear | stab. ens. | +0.121 | [-0.041, +0.283] | 0.122 | 0.731 |
| GNN vs linear | recovery AUPRC | +0.060 | [-0.004, +0.123] | 0.062 | 0.432 |
| GNN vs linear | AUROC, shift 0.5 SD | +0.017 | [-0.014, +0.048] | 0.235 | 0.790 |
| GNN vs linear | AUROC, shift 1 SD | +0.013 | [-0.019, +0.044] | 0.366 | 0.790 |
| GNN vs linear | AUROC, shift 2 SD | -0.000 | [-0.028, +0.027] | 0.979 | 0.979 |
| GNN vs MLP | AUROC (ens.) | +0.003 | [-0.026, +0.032] | 0.795 | 1.000 |
| GNN vs MLP | stab. single | -0.070 | [-0.190, +0.050] | 0.212 | 1.000 |
| GNN vs MLP | stab. ens. | -0.086 | [-0.222, +0.051] | 0.181 | 1.000 |
| GNN vs MLP | recovery AUPRC | -0.036 | [-0.092, +0.021] | 0.180 | 1.000 |
| GNN vs MLP | AUROC, shift 0.5 SD | +0.003 | [-0.027, +0.033] | 0.816 | 1.000 |
| GNN vs MLP | AUROC, shift 1 SD | +0.001 | [-0.030, +0.031] | 0.956 | 1.000 |
| GNN vs MLP | AUROC, shift 2 SD | -0.006 | [-0.034, +0.022] | 0.636 | 1.000 |

## Synthetic cohort, Cox survival (12 datasets)

| method | C-index (ens.) | C-index (single) | stab. single | stab. ens. | recovery AUPRC |
|---|---|---|---|---|---|
| flat_linear | 0.612 ± 0.034 | 0.598 ± 0.031 | 0.098 ± 0.068 | 0.209 ± 0.124 | 0.171 ± 0.055 |
| flat_mlp | 0.621 ± 0.029 | 0.612 ± 0.028 | 0.230 ± 0.056 | 0.412 ± 0.072 | 0.229 ± 0.066 |
| gnn_nograph | 0.609 ± 0.038 | 0.593 ± 0.033 | 0.092 ± 0.042 | 0.139 ± 0.087 | 0.166 ± 0.039 |
| gnn_shuffled | 0.604 ± 0.041 | 0.587 ± 0.034 | 0.087 ± 0.068 | 0.152 ± 0.092 | 0.186 ± 0.073 |
| gnn | 0.612 ± 0.044 | 0.595 ± 0.040 | 0.115 ± 0.082 | 0.230 ± 0.137 | 0.216 ± 0.088 |

Paired t-test, Holm over metrics:

| comparison | metric | a − b | 95% CI | p | Holm p |
|---|---|---|---|---|---|
| graph vs node-shuffled graph | C-index (ens.) | +0.009 | [+0.001, +0.017] | 0.034 | 0.087 |
| graph vs node-shuffled graph | C-index (single) | +0.008 | [+0.001, +0.016] | 0.026 | 0.087 |
| graph vs node-shuffled graph | stab. single | +0.029 | [+0.003, +0.055] | 0.030 | 0.087 |
| graph vs node-shuffled graph | stab. ens. | +0.077 | [+0.033, +0.122] | 0.003 | 0.015 |
| graph vs node-shuffled graph | recovery AUPRC | +0.030 | [+0.005, +0.055] | 0.022 | 0.087 |
| graph vs no graph | C-index (ens.) | +0.003 | [-0.008, +0.015] | 0.534 | 1.000 |
| graph vs no graph | C-index (single) | +0.002 | [-0.009, +0.014] | 0.655 | 1.000 |
| graph vs no graph | stab. single | +0.024 | [-0.012, +0.060] | 0.175 | 0.524 |
| graph vs no graph | stab. ens. | +0.091 | [+0.012, +0.169] | 0.028 | 0.111 |
| graph vs no graph | recovery AUPRC | +0.051 | [+0.013, +0.088] | 0.012 | 0.062 |
| GNN vs linear | C-index (ens.) | +0.000 | [-0.022, +0.023] | 0.981 | 1.000 |
| GNN vs linear | C-index (single) | -0.002 | [-0.024, +0.019] | 0.816 | 1.000 |
| GNN vs linear | stab. single | +0.018 | [-0.048, +0.084] | 0.570 | 1.000 |
| GNN vs linear | stab. ens. | +0.020 | [-0.091, +0.132] | 0.694 | 1.000 |
| GNN vs linear | recovery AUPRC | +0.046 | [-0.006, +0.097] | 0.078 | 0.391 |
| GNN vs MLP | C-index (ens.) | -0.009 | [-0.034, +0.017] | 0.473 | 0.946 |
| GNN vs MLP | C-index (single) | -0.016 | [-0.039, +0.007] | 0.150 | 0.450 |
| GNN vs MLP | stab. single | -0.114 | [-0.170, -0.059] | 0.001 | 0.003 |
| GNN vs MLP | stab. ens. | -0.183 | [-0.265, -0.101] | 0.000 | 0.002 |
| GNN vs MLP | recovery AUPRC | -0.013 | [-0.052, +0.026] | 0.475 | 0.946 |

## Graph-noise sweep (4 datasets, fixed hyper-parameters)

|                      |   auc_ens |   stab_ens_kuncheva_topk |   rec_ens_auprc |
|:---------------------|----------:|-------------------------:|----------------:|
| ('flat_linear', 0.0) |     0.767 |                    0.303 |           0.341 |
| ('flat_linear', 0.2) |     0.767 |                    0.303 |           0.341 |
| ('flat_linear', 0.4) |     0.767 |                    0.303 |           0.341 |
| ('flat_linear', 0.6) |     0.767 |                    0.303 |           0.341 |
| ('flat_linear', 0.8) |     0.767 |                    0.303 |           0.341 |
| ('flat_mlp', 0.0)    |     0.778 |                    0.583 |           0.432 |
| ('flat_mlp', 0.2)    |     0.778 |                    0.583 |           0.432 |
| ('flat_mlp', 0.4)    |     0.778 |                    0.583 |           0.432 |
| ('flat_mlp', 0.6)    |     0.778 |                    0.583 |           0.432 |
| ('flat_mlp', 0.8)    |     0.778 |                    0.583 |           0.432 |
| ('gnn', 0.0)         |     0.8   |                    0.583 |           0.509 |
| ('gnn', 0.2)         |     0.798 |                    0.553 |           0.506 |
| ('gnn', 0.4)         |     0.795 |                    0.539 |           0.47  |
| ('gnn', 0.6)         |     0.794 |                    0.583 |           0.46  |
| ('gnn', 0.8)         |     0.791 |                    0.509 |           0.439 |
| ('gnn_nograph', 0.0) |     0.77  |                    0.368 |           0.37  |
| ('gnn_nograph', 0.2) |     0.77  |                    0.368 |           0.37  |
| ('gnn_nograph', 0.4) |     0.77  |                    0.368 |           0.37  |
| ('gnn_nograph', 0.6) |     0.77  |                    0.368 |           0.37  |
| ('gnn_nograph', 0.8) |     0.77  |                    0.368 |           0.37  |

## Ensemble size (4 datasets)

|                    |   kuncheva |   auprc |
|:-------------------|-----------:|--------:|
| ('flat_linear', 1) |      0.163 |   0.21  |
| ('flat_linear', 2) |      0.313 |   0.285 |
| ('flat_linear', 4) |      0.461 |   0.34  |
| ('flat_linear', 8) |      0.566 |   0.39  |
| ('flat_mlp', 1)    |      0.346 |   0.282 |
| ('flat_mlp', 2)    |      0.508 |   0.334 |
| ('flat_mlp', 4)    |      0.632 |   0.367 |
| ('flat_mlp', 8)    |      0.711 |   0.392 |
| ('gnn', 1)         |      0.355 |   0.338 |
| ('gnn', 2)         |      0.492 |   0.399 |
| ('gnn', 4)         |      0.625 |   0.426 |
| ('gnn', 8)         |      0.737 |   0.455 |
| ('gnn_nograph', 1) |      0.168 |   0.234 |
| ('gnn_nograph', 2) |      0.289 |   0.304 |
| ('gnn_nograph', 4) |      0.406 |   0.379 |
| ('gnn_nograph', 8) |      0.566 |   0.42  |

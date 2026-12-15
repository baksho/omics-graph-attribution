Mean ± SD over 3 synthetic datasets.

| method | AUROC single | AUROC ens. | Stab. single | Stab. ens. | Spearman ens. | AUPRC single | AUPRC ens. | Pathway AUPRC ens. |
|---|---|---|---|---|---|---|---|---|
| flat_linear | 0.699 ± 0.021 | 0.744 ± 0.025 | 0.081 ± 0.011 | 0.279 ± 0.037 | 0.310 ± 0.024 | 0.189 ± 0.048 | 0.337 ± 0.088 | 0.963 ± 0.027 |
| flat_mlp | 0.741 ± 0.013 | 0.759 ± 0.013 | 0.299 ± 0.019 | 0.639 ± 0.072 | 0.698 ± 0.014 | 0.315 ± 0.083 | 0.445 ± 0.146 | 1.000 ± 0.000 |
| gnn_nograph | 0.726 ± 0.028 | 0.777 ± 0.014 | 0.173 ± 0.030 | 0.475 ± 0.105 | 0.455 ± 0.008 | 0.248 ± 0.047 | 0.418 ± 0.096 | 1.000 ± 0.000 |
| gnn_shuffled | 0.634 ± 0.027 | 0.696 ± 0.022 | 0.065 ± 0.037 | 0.225 ± 0.102 | 0.307 ± 0.026 | 0.164 ± 0.053 | 0.271 ± 0.122 | 0.929 ± 0.075 |
| gnn | 0.657 ± 0.020 | 0.723 ± 0.021 | 0.125 ± 0.032 | 0.389 ± 0.047 | 0.399 ± 0.036 | 0.205 ± 0.072 | 0.328 ± 0.132 | 0.986 ± 0.025 |
| gnn_gate | 0.681 ± 0.026 | 0.752 ± 0.021 | 0.112 ± 0.032 | 0.311 ± 0.062 | 0.374 ± 0.043 | 0.207 ± 0.053 | 0.329 ± 0.097 | 0.993 ± 0.013 |

Paired differences (a - b), mean ± SD over datasets, and number of datasets where a > b:

| comparison | metric | a - b | a wins |
|---|---|---|---|
| graph vs node-shuffled graph | auc_ens | 0.028 ± 0.001 | 3/3 |
| graph vs node-shuffled graph | stab_single_kuncheva_topk | 0.060 ± 0.006 | 3/3 |
| graph vs node-shuffled graph | stab_ens_kuncheva_topk | 0.165 ± 0.125 | 3/3 |
| graph vs node-shuffled graph | rec_single_auprc | 0.040 ± 0.024 | 3/3 |
| graph vs node-shuffled graph | rec_ens_auprc | 0.057 ± 0.057 | 3/3 |
| graph vs no graph | auc_ens | -0.054 ± 0.024 | 0/3 |
| graph vs no graph | stab_single_kuncheva_topk | -0.048 ± 0.042 | 0/3 |
| graph vs no graph | stab_ens_kuncheva_topk | -0.086 ± 0.061 | 0/3 |
| graph vs no graph | rec_single_auprc | -0.043 ± 0.044 | 1/3 |
| graph vs no graph | rec_ens_auprc | -0.090 ± 0.061 | 0/3 |
| GNN vs linear | auc_ens | -0.021 ± 0.007 | 0/3 |
| GNN vs linear | stab_single_kuncheva_topk | 0.044 ± 0.023 | 3/3 |
| GNN vs linear | stab_ens_kuncheva_topk | 0.111 ± 0.082 | 3/3 |
| GNN vs linear | rec_single_auprc | 0.016 ± 0.025 | 2/3 |
| GNN vs linear | rec_ens_auprc | -0.009 ± 0.054 | 1/3 |
| gene gate + L1 vs plain GNN | auc_ens | 0.028 ± 0.010 | 3/3 |
| gene gate + L1 vs plain GNN | stab_single_kuncheva_topk | -0.013 ± 0.018 | 1/3 |
| gene gate + L1 vs plain GNN | stab_ens_kuncheva_topk | -0.079 ± 0.059 | 0/3 |
| gene gate + L1 vs plain GNN | rec_single_auprc | 0.002 ± 0.019 | 2/3 |
| gene gate + L1 vs plain GNN | rec_ens_auprc | 0.001 ± 0.041 | 1/3 |

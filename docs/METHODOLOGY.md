# Methodology

## Question
Given multi-omics profiles on a gene graph, (1) does the graph help prediction, and (2) are the
resulting gene attributions *stable* under resampling and *correct* about which genes matter?
Novelty is not claimed: graph neural networks on PPI/pathway graphs for omics are well studied.
The contribution is a small, honest, reproducible evaluation harness with ground truth and controls.

## Data model
`X[n, g, c]`: sample n, gene g, omic layer c. One gene graph (edge list, optionally built from
pathway membership) is shared by all samples. Features are z-scored per (gene, omic) with
statistics from the training bootstrap only.

## Model (`omicsgraph.models.OmicsGNN`)
1. per-gene embedding of the C omic values (shared weights),
2. L graph-convolution layers  `h <- GELU(W_self h + W_nb A_hat h)`,  `A_hat = D^-1/2 (A+I) D^-1/2`,
3. per-gene readout `logits = sum_g R_g^T h_g + b` (gene identity enters here; each gene contributes additively).
Optional per-gene gate (multiplicative scalar on a gene's inputs) with an L1 penalty.

## Attribution
Integrated gradients (zero baseline = training-mean profile after z-scoring, midpoint rule, 32 steps) of the
*margin* of the predicted class, `logit_c - mean_{k != c} logit_k` (invariant to the softmax gauge freedom).
Gene importance = mean over test rows of `sum_omics |IG|`, normalised to sum 1. Completeness
(`sum IG = m(x) - m(baseline)`) is unit-tested and its gap is logged on every run.

## Stability protocol
Per dataset and method: E x M members, each a stratified bootstrap of the training split, early-stopped on its
out-of-bag rows. All members attribute the same held-out test rows. Reported:
* **single-model stability**: mean pairwise agreement over all E*M members;
* **ensemble stability**: mean pairwise agreement between E independent ensembles (each = mean of M members' importance);
* agreement = Spearman rank correlation of full importance vectors, and the Kuncheva consistency index of the
  top-k sets (chance-corrected: 0 for random subsets, 1 for identical; Jaccard is also stored).

## Ground truth and controls
Synthetic data (`omicsgraph.data.synthetic`) plant driver genes in driver pathways, so recovery (AUPRC, precision@k)
can be measured at gene and pathway level. Controls that share all hyper-parameters with the full GNN:
* `gnn_nograph`: identity adjacency (no message passing),
* `gnn_shuffled`: same topology, node labels randomly permuted (graph present but biologically meaningless).
A graph benefit is only credited if the real graph beats *both*.

## Hyper-parameter selection (nested, equal budget)
Inside every outer training set (never the test rows), `omicsgraph.tuning.select_config` runs a 3-fold inner CV over
**5 candidates per method** (the same budget for every method, ablations included) and scores each candidate by macro
one-vs-rest AUROC (C-index for Cox models). The **1-SE rule** picks the most regularised candidate whose mean score is within one
standard error of the best. Candidates are ordered by a regularisation convention fixed in advance, and stability and recovery are never
used for selection. Grids (hidden, dropout, l2, lr varied jointly): GNN variants `{h32,d0.2,0.03,5e-3}, {h16,d0.5,0.03,5e-3}, {h16,d0.5,0.1,5e-3},
{h16,d0.5,0.3,5e-3}, {h8,d0.5,0.3,2e-3}`; MLP `{h128,d0.1,0.03,1e-3}, {h64,d0.2,0.03,3e-4}, {h64,d0.2,0.1,3e-4}, {h64,d0.5,0.3,3e-4},
{h32,d0.5,0.3,3e-4}`; ridge l2 {2,4,8,16,32}. This is a small, hand-designed grid, not a search; the grids are in `omicsgraph.tuning`.
The previous l2-only grids are kept as `L2_ONLY_GRIDS` for the sensitivity run.

**Gate strength.** The L1 strength of `gnn_gate` is chosen by the same rule over {0.002, 0.005, 0.02, 0.05, 0.08}, i.e. it is fixed *by a
rule before looking at test results*. Because it is chosen from the inner folds, it costs a little AUROC at most; in the
reported runs the gate did not help, so the rule did not hide a benefit.

> **Researcher-degrees-of-freedom disclosure.** In the first version of this repository (3 synthetic datasets) the gate
> strength 0.02 and the GNN hyper-parameters were chosen by hand on a single tuning dataset. That is a forking-paths
> flaw: the numbers of that first run are not comparable to the nested-CV numbers reported now and have been replaced.
> Early stopping of every network uses out-of-bag rows of its own bootstrap sample only.

## Significance testing
* **Synthetic cohort** (independent datasets): paired t-test over datasets with a 95% CI, plus a Wilcoxon signed-rank p and
  win counts; Holm correction over the metrics within each comparison.
* **Real cohort** (repeated random splits of one dataset): splits share patients, so the plain paired t-test is
  anti-conservative. We use the **Nadeau-Bengio corrected resampled t-test**, variance factor `1/R + n_test/n_train`,
  Holm-adjusted over metrics within each comparison. Calibration of both tests under the null is unit-tested.
* All p-values describe *this* benchmark; they do not license claims about other cohorts or diseases.

## Distribution shift (synthetic only)
Test rows receive an additive per-(gene, omic) offset of `strength x train SD x N(0,1)`, drawn once per dataset
(strengths 0.5, 1, 2). **Caveat:** AUROC is rank based, so a constant offset leaves the ranking of a *linear* model
exactly unchanged. The flat linear baseline is therefore trivially invariant in this test; the comparison is informative
for the non-linear models only. Real splits were not shifted.

## Multi-class
Supported by the whole pipeline (softmax outputs, per-class margins for IG, macro OvR AUROC, balanced accuracy, macro-F1).
Synthetic 3-class data assign each driver pathway to one class (`pathway % K`); the real cohort has 5 PAM50 classes.
Attribution target is the margin of the predicted class.

## Survival
Cox proportional-hazards networks: a single log-risk output, Breslow negative partial log-likelihood with tie groups, Harrell C-index,
integrated gradients of the log-risk, nested tuning scored by inner-fold C-index (same grids as above). Synthetic survival uses the
standardised oracle score as log-hazard, exponential event times and exponential censoring tuned to ~50% events. The loss and the C-index are
unit-tested against brute-force implementations. The real cohort has 85 events in 689 patients, so power is very low.

## Known limitations
* Attributions are predictive, not causal; correlated proxy genes legitimately share credit.
* The real cohort's labels (PAM50) are computed from expression, so AUROC is near ceiling and "recovery" against the 11 PAM50
  genes among the 1000 selected is a plausibility check, not ground truth. One cohort, one disease.
* Grids are small and several winners sit at a grid edge (GNN: least regularised candidate in 14 of 24 synthetic datasets; MLP: most regularised in 21 of 24), so a wider search could change the GNN-vs-MLP comparison again.
* Methylation is the mean over promoter probes; STRING v11 is old (2019).

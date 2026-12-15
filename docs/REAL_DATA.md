# Final real cohort used for all reported results

**TCGA-BRCA PanCancer Atlas (cBioPortal datahub) + STRING v11.0.** Built by `scripts/prepare_brca_datahub.py` (raw files from the
datahub, study `brca_tcga_pan_can_atlas_2018`) and `scripts/prepare_string.py` (STRING matrix from related-sciences/string-protein-network).

| item | value |
|---|---|
| samples | 689 primary tumours with a PAM50 subtype and all three layers (LumA 360, LumB 136, Basal 120, Her2 42, Normal 31) |
| layers | mRNA log2(RSEM+1), copy number log2 ratio, methylation = mean beta over promoter probes |
| genes | 1000: measured in all layers, with >= 1 STRING edge, highest mRNA variance. No label is used |
| graph | STRING v11.0, combined score >= 400: 3539 edges among the 1000 genes. **Reactome is not used** |
| truth proxy | 11 PAM50 genes among the 1000 (plausibility check only) |
| survival | overall survival, 85 events, in `survival.csv` |

The sections below describe two earlier exploratory cohort builds (MOGONET release; a 981-patient mRNA + copy-number build) that used
a Reactome co-membership graph. They are kept for provenance and are **not** part of the reported results.

---

# Real cohort: TCGA-BRCA (MOGONET release) + Reactome pathways

**Source.** `BRCA/` folder of the public MOGONET repository (txWang/MOGONET on GitHub): 875 TCGA-BRCA samples,
mRNA (1000 features), DNA methylation (1000 gene-level features), miRNA (503 features, not gene-level, not used),
5 class labels (PAM50-type; the class names are not documented upstream, so they are called classes 0-4 here).
Pathways: Reactome `ReactomePathways.gmt`.
Run `python scripts/prepare_brca_mogonet.py --out data/brca` to download and clean it.

**Provenance caveat (unverified).** Features are the upstream authors' preprocessed, min-max scaled, pre-selected
sets. I believe feature selection used the class labels, which would make absolute AUROCs optimistic for every
method, and makes "important gene" lists partly a product of that pre-selection. I have not confirmed this.

**Integrity problems found and handled.**
* 94 groups of samples are byte-identical in all omics. In 80 of them the class labels disagree, and 40 groups straddle
  the upstream train/test split (leakage in that split). Class 0 is the most affected (79 of its 115 rows).
* Rule applied (no assumption about which label is right): drop every row of a conflicting group; keep one row of
  consistent groups. 875 -> 698 samples; class counts [115,131,46,436,147] -> [34,117,40,382,125].
* After cleaning, marker genes behave as the PAM50 biology predicts (ESR1/FOXA1 high in classes 3 and 4, FOXC1 and
  CDC20 high in class 1), which supports the labels being correctly aligned. The cause of the duplicates is unknown.

**Gene axis.** mRNA and methylation features share only 120 gene symbols, so the cohort uses the *union* (1879 genes);
a layer that does not measure a gene is filled with a constant 0 (uninformative after z-scoring), 47 % per layer.
Only genes in at least one Reactome pathway are kept: 970 genes.

**Graph.** Reactome co-membership: two genes are linked if they share a pathway with <= 30 mapped genes (cap chosen
from graph density alone, mean degree 30; larger caps give hairball graphs). 970 nodes, 14,442 edges, 64 isolated.
A true PPI network (STRING) was not reachable from the build environment.

---

# Primary real cohort: TCGA-BRCA PanCancer Atlas via cBioPortal (added 2026-12-14)

The MOGONET files above are kept as a secondary check. The primary real cohort is built by
`scripts/prepare_brca_cbioportal.py` from cBioPortal study `brca_tcga_pan_can_atlas_2018`:

| item | value |
|---|---|
| samples | 981 patients (one primary-tumour sample each) with a published PAM50 `SUBTYPE`; no duplicate rows found |
| classes | LumA 499, LumB 197, Basal 171, Her2 78, Normal 36 (named, not inferred) |
| layers | mRNA (RNA-seq V2 RSEM, log2(x+1)) and copy number (log2 ratio), both gene-level |
| genes | 798 after pathway filter: seeded random 1,200 of the Reactome-mapped protein-coding genes, then the 800 with highest mRNA variance. **No label is used.** |
| graph | Reactome co-membership, pathways with <= 30 genes: 11,436 edges, 490 pathways |
| survival | OS/DFS months and status saved in `survival.csv` for a later survival benchmark |

Limitations to state with every result on this cohort:
* The labels are PAM50 calls made *from expression*, so mRNA is close to label-defining; high AUROC is expected
  and does not show that the model discovered biology.
* The random gene subsample contains only 5 of the 50 PAM50 genes, so recovery against PAM50 is a weak plausibility
  check on very few genes, not ground truth.
* Methylation is available only as probe-level generic assays (no probe-to-gene map reachable), so it is not used.
* One cohort, one disease: repeated splits support inference about this population only, not about other cohorts.

Access note: the build sandbox allows cBioPortal only through a plugin whitelist that excludes bulk matrix downloads,
so the script fetches one gene at a time (about 1.5 s per gene, 30 minutes for 1,200 genes; cached and resumable).
Outside such a sandbox any cBioPortal client works. GDC and STRING were refused by the sandbox network
(only Hugging Face's file host and cBioPortal were opened), so the graph is Reactome pathways, not a PPI network.

"""Build the TCGA-BRCA 3-omics cohort from cBioPortal's bulk datahub files (no label is used to pick features).

Inputs in --raw (public cBioPortal/datahub, study brca_tcga_pan_can_atlas_2018):
  data_mrna_seq_v2_rsem.txt, data_log2_cna.txt, data_methylation_hm450.txt, data_clinical_patient.txt
  (download: https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/brca_tcga_pan_can_atlas_2018/<file>)
Layers (gene level):  mRNA log2(RSEM+1);  copy-number log2 ratio;  methylation = mean beta over promoter probes
  (TSS200, TSS1500, 5'UTR, 1stExon) of the gene.
Samples: primary tumours (-01) with a PAM50 SUBTYPE and all three layers.
Genes:   measured in all layers and with >= 1 STRING edge (score >= min-score); the `--n-genes` with highest mRNA
  variance over all samples. Labels: PAM50 SUBTYPE, saved with survival to `survival.csv`.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

LABELS = {"BRCA_LumA": 0, "BRCA_LumB": 1, "BRCA_Basal": 2, "BRCA_Her2": 3, "BRCA_Normal": 4}
PROMOTER = {"TSS200", "TSS1500", "5'UTR", "1stExon"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/cbioportal_brca")
    ap.add_argument("--string", default="data/string/string_v11_edges_ge700.csv.gz")
    ap.add_argument("--out", default="data/brca_3omics")
    ap.add_argument("--n-genes", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    clin = pd.read_csv(os.path.join(a.raw, "data_clinical_patient.txt"), sep="\t", comment="#").set_index("PATIENT_ID")
    clin = clin[clin["SUBTYPE"].isin(LABELS)]

    rna = pd.read_csv(os.path.join(a.raw, "data_mrna_seq_v2_rsem.txt"), sep="\t").dropna(subset=["Hugo_Symbol"])
    rna = rna.drop(columns="Entrez_Gene_Id").groupby("Hugo_Symbol").mean()
    cna = pd.read_csv(os.path.join(a.raw, "data_log2_cna.txt"), sep="\t").dropna(subset=["Hugo_Symbol"])
    cna = cna.drop(columns="Entrez_Gene_Id", errors="ignore").groupby("Hugo_Symbol").mean()
    me = pd.read_csv(os.path.join(a.raw, "data_methylation_hm450.txt"), sep="\t")
    me = me.dropna(subset=["NAME"])
    me = me[me["DESCRIPTION"].fillna("").apply(lambda s: bool(PROMOTER & set(str(s).split(";"))))]
    me = me.assign(gene=me["NAME"].str.split(";")).explode("gene")
    me = me.drop(columns=["ENTITY_STABLE_ID", "NAME", "DESCRIPTION", "TRANSCRIPT_ID"]).groupby("gene").mean()

    samples = [f"{p}-01" for p in clin.index]
    samples = [s for s in samples if s in rna.columns and s in cna.columns and s in me.columns]
    patients = [s[:-3] for s in samples]
    rna, cna, me = rna[samples], cna[samples], me[samples]

    e = pd.read_csv(a.string)
    in_string = set(e.a) | set(e.b)
    genes = [g for g in rna.index if g in cna.index and g in me.index and g.upper() in in_string]
    r = np.log2(rna.loc[genes].clip(lower=0) + 1)
    ok = [g for g in genes if r.loc[g].notna().all() and cna.loc[g].isna().mean() < 0.05 and me.loc[g].isna().mean() < 0.2]
    sel = list(r.loc[ok].var(axis=1).sort_values(ascending=False).index[: a.n_genes])

    def tab(m, fill):
        t = m.loc[sel].T
        t = t.fillna(t.median()) if fill == "median" else t.fillna(0.0)
        t.index = patients
        return t

    tab(r, "median").to_csv(os.path.join(a.out, "mrna.csv.gz"))
    tab(cna, "zero").to_csv(os.path.join(a.out, "cna.csv.gz"))
    tab(me, "median").to_csv(os.path.join(a.out, "methylation.csv.gz"))
    lab = clin.loc[patients]
    pd.DataFrame({"label": lab["SUBTYPE"].map(LABELS), "subtype": lab["SUBTYPE"]}).to_csv(os.path.join(a.out, "labels.csv"))
    lab[["OS_MONTHS", "OS_STATUS", "DFS_MONTHS", "DFS_STATUS"]].to_csv(os.path.join(a.out, "survival.csv"))
    pam50 = "ACTR3B ANLN BAG1 BCL2 BIRC5 BLVRA CCNB1 CCNE1 CDC20 CDC6 CDH3 CENPF CEP55 CXXC5 EGFR ERBB2 ESR1 EXO1 FGFR4 FOXA1 FOXC1 GPR160 GRB7 KIF2C KRT14 KRT17 KRT5 MAPT MDM2 MELK MIA MKI67 MLPH MMP11 MYBL2 NAT1 NDC80 NUF2 ORC6 PGR PHGDH PTTG1 RRM2 SFRP1 SLC39A6 TMEM45B TYMS UBE2C UBE2T".split()
    rep = dict(n_samples=len(patients), n_genes=len(sel), n_genes_with_all_layers_and_string=len(ok),
               class_counts=lab["SUBTYPE"].value_counts().to_dict(), label_map=LABELS,
               pam50_among_selected=[g for g in pam50 if g in sel], n_pam50_among_selected=sum(g in sel for g in pam50))
    json.dump(rep, open(os.path.join(a.out, "cleaning_report.json"), "w"), indent=2)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

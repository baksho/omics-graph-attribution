"""Build a TCGA-BRCA (PanCancer Atlas) cohort for omicsgraph from cBioPortal, one gene at a time.

Layers (gene-level, one gene axis):  mRNA (RNA-seq V2 RSEM, log2(x+1))  and  copy number (log2 ratio).
Labels:   PAM50 `SUBTYPE` (published clinical annotation): LumA / LumB / Basal / Her2 / Normal.
Survival: OS_/DFS_ months and status are saved for a later survival benchmark.
Pathways: Reactome GMT (reactome.org, https://reactome.org/download/current/ReactomePathways.gmt.zip).

Network access: the sandbox only lets cBioPortal requests through that the `sci-bio-cancer-genomics` plugin declares,
which excludes bulk POST matrix downloads. This script therefore uses that plugin's client (`science_skill_client`)
and its declared per-gene GET `molecular-data`, ~3 requests per gene. Set SKILL_DIR if the plugin is elsewhere;
outside the sandbox, any cBioPortal client with the same endpoints works.

Gene selection is label-free: a seeded random sample of `--n-candidates` Reactome-mapped protein-coding genes,
then the `--n-genes` with highest mRNA variance over all samples. Per-gene results are cached, so the run resumes.

Usage:  python scripts/prepare_brca_cbioportal.py --out data/brca_cbio [--n-candidates 1200 --n-genes 800] [--seed 0]
"""
import argparse
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd

STUDY = "brca_tcga_pan_can_atlas_2018"
PROF = {"mrna": f"{STUDY}_rna_seq_v2_mrna", "cna": f"{STUDY}_log2CNA"}
REACTOME = "https://reactome.org/download/current/ReactomePathways.gmt.zip"
LABELS = {"BRCA_LumA": 0, "BRCA_LumB": 1, "BRCA_Basal": 2, "BRCA_Her2": 3, "BRCA_Normal": 4}
PAM50 = ("ACTR3B ANLN BAG1 BCL2 BIRC5 BLVRA CCNB1 CCNE1 CDC20 CDC6 CDH3 CENPF CEP55 CXXC5 EGFR ERBB2 ESR1 EXO1 FGFR4 "
         "FOXA1 FOXC1 GPR160 GRB7 KIF2C KRT14 KRT17 KRT5 MAPT MDM2 MELK MIA MKI67 MLPH MMP11 MYBL2 NAT1 NDC80 NUF2 "
         "ORC6 PGR PHGDH PTTG1 RRM2 SFRP1 SLC39A6 TMEM45B TYMS UBE2C UBE2T").split()
DEFAULT_SKILL_DIR = ("/root/.claude/plugins/synced/26fcdfdb-78d3-4521-becd-e50a450ff4d0_e2d821d3-24eb-4ecd-8de2-68fa3d30a002/"
                     "sci-bio-cancer-genomics/skills/sci-bio-cancer-genomics")


def load_client():
    skill_dir = os.environ.get("SKILL_DIR", DEFAULT_SKILL_DIR)
    exec(open(os.path.join(skill_dir, "kernel.py")).read(), {"SKILL_DIR": skill_dir})  # registers the client module
    import science_skill_client
    return science_skill_client.Client("cBioPortal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/brca_cbio")
    ap.add_argument("--n-candidates", type=int, default=1200)
    ap.add_argument("--n-genes", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-budget", type=float, default=1e9, help="stop fetching after this many seconds (resume later)")
    args = ap.parse_args()
    import time
    t0 = time.time()
    os.makedirs(os.path.join(args.out, "cache"), exist_ok=True)
    c = load_client()
    get = c.get_json

    gmt = os.path.join(args.out, "reactome.gmt")
    if not os.path.exists(gmt):
        import requests  # reactome.org is a plain public download, not cBioPortal
        z = zipfile.ZipFile(io.BytesIO(requests.get(REACTOME, timeout=180).content))
        open(gmt, "wb").write(z.read(z.namelist()[0]))
    symbols = sorted({g for ln in open(gmt) for g in ln.rstrip("\n").split("\t")[2:] if g})
    rng = np.random.RandomState(args.seed)
    cand = [symbols[i] for i in rng.permutation(len(symbols))]

    # cohort: patients with a PAM50 label and a primary-tumour sample in both layers
    clin = get("/api/studies/{study_id}/{list}", path={"study_id": STUDY, "list": "clinical-data"},
               query={"clinicalDataType": "PATIENT", "attributeId": "SUBTYPE", "projection": "SUMMARY", "pageSize": "10000"})
    sub = {r["patientId"]: r["value"] for r in clin if r["value"] in LABELS}
    lists = {k: set(get("/api/sample-lists/{sample_list_id}/sample-ids", path={"sample_list_id": v})) for k, v in PROF.items()}
    pats = [p for p in sorted(sub) if all(f"{p}-01" in s for s in lists.values())]
    sids = [f"{p}-01" for p in pats]
    print("cohort:", len(pats), "patients", flush=True)

    # per-gene fetch (resumable)
    done = []
    for sym in cand:
        if len(done) >= args.n_candidates:
            break
        f = os.path.join(args.out, "cache", f"{sym}.json")
        if os.path.exists(f):
            rec = json.load(open(f))
        else:
            if time.time() - t0 > args.time_budget:
                break
            try:
                g = get("/api/genes/{gene_id}", path={"gene_id": sym})
            except Exception as e:  # unknown symbol / refused: record and skip
                json.dump({"sym": sym, "skip": str(e)[:120]}, open(f, "w"))
                continue
            if g.get("type") != "protein-coding":
                json.dump({"sym": sym, "skip": "not protein-coding"}, open(f, "w"))
                continue
            rec = {"sym": sym, "entrez": g["entrezGeneId"]}
            for k, pid in PROF.items():
                rows = get("/api/molecular-profiles/{molecular_profile_id}/{data}",
                           path={"molecular_profile_id": pid, "data": "molecular-data"},
                           query={"sampleListId": pid, "entrezGeneId": str(g["entrezGeneId"]), "projection": "SUMMARY"})
                rec[k] = {r["sampleId"]: r["value"] for r in rows}
            json.dump(rec, open(f, "w"))
        if "skip" not in rec:
            done.append(rec)
        if len(done) % 50 == 0 and done:
            print(f"  {len(done)} genes fetched ({time.time() - t0:.0f}s)", flush=True)
    if len(done) < args.n_candidates:
        print(f"INCOMPLETE: {len(done)}/{args.n_candidates} genes cached; rerun to resume", flush=True)
        return

    def mat(k):
        m = pd.DataFrame({r["sym"]: pd.Series(r[k]) for r in done}).reindex(sids)
        return m.apply(pd.to_numeric, errors="coerce")      # missing values arrive as text ("NA") or null

    mrna = np.log2(mat("mrna").clip(lower=0) + 1)
    cna = mat("cna")
    ok = [g for g in mrna.columns if mrna[g].isna().mean() < 0.05 and cna[g].isna().mean() < 0.05]
    sel = list(mrna[ok].var().sort_values(ascending=False).index[: args.n_genes])
    mrna, cna = mrna[sel], cna[sel]
    mrna = mrna.fillna(mrna.median())
    cna = cna.fillna(0.0)
    idx = pats
    mrna.index = cna.index = idx
    labels = pd.DataFrame({"label": [LABELS[sub[p]] for p in idx], "subtype": [sub[p] for p in idx]}, index=idx)
    sv = pd.DataFrame(get("/api/studies/{study_id}/{list}", path={"study_id": STUDY, "list": "clinical-data"},
                          query={"clinicalDataType": "PATIENT", "projection": "SUMMARY", "pageSize": "100000"}))
    sv = sv[sv.clinicalAttributeId.isin(["OS_MONTHS", "OS_STATUS", "DFS_MONTHS", "DFS_STATUS"])]
    sv = sv.pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first").reindex(idx)

    mrna.to_csv(os.path.join(args.out, "mrna.csv.gz"))
    cna.to_csv(os.path.join(args.out, "cna.csv.gz"))
    labels.to_csv(os.path.join(args.out, "labels.csv"))
    sv.to_csv(os.path.join(args.out, "survival.csv"))
    rep = dict(source=f"cBioPortal {STUDY}", n_samples=len(idx), n_candidates=len(done), n_genes=len(sel),
               class_counts=labels["subtype"].value_counts().to_dict(), label_map=LABELS, seed=args.seed,
               pam50_among_selected=[g for g in PAM50 if g in sel], n_pam50_among_selected=sum(g in sel for g in PAM50))
    json.dump(rep, open(os.path.join(args.out, "cleaning_report.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

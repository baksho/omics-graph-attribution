"""Download and clean a real TCGA-BRCA multi-omics cohort (+ Reactome pathways) for omicsgraph.

Source of the omics/labels: the public MOGONET repository (Wang et al., Nat. Commun. 2021),
BRCA folder: mRNA expression (1000 features, 'SYMBOL|EntrezID'), DNA methylation (1000 features, gene-level
names), miRNA (503, not gene-level -> NOT used) and 5 PAM50-type class labels for 875 TCGA-BRCA samples.
Values are the authors' preprocessed, min-max scaled features. Pathways: Reactome ReactomePathways.gmt.

Data-integrity cleaning (found by inspection, see docs/REAL_DATA.md):
  * 94 groups of samples have byte-identical profiles in all three omics; 80 of those groups carry
    CONFLICTING class labels and 40 straddle the authors' train/test split.
  * Rule applied here (no assumption about which label is right): drop every row of any identical-profile
    group whose labels disagree; in groups whose labels agree keep one row.

Usage: python scripts/prepare_brca_mogonet.py --out data/brca
Writes: mrna.csv.gz, methylation.csv.gz, labels.csv, reactome.gmt, cleaning_report.json
"""
import argparse
import hashlib
import io
import json
import os
import urllib.request
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd

RAW = "https://raw.githubusercontent.com/txWang/MOGONET/main/BRCA/"
REACTOME = "https://reactome.org/download/current/ReactomePathways.gmt.zip"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def table(name: str) -> np.ndarray:
    return np.loadtxt(io.BytesIO(fetch(RAW + name)), delimiter=",")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/brca")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X = {i: np.vstack([table(f"{i}_tr.csv"), table(f"{i}_te.csv")]) for i in (1, 2)}
    y = np.concatenate([table("labels_tr.csv"), table("labels_te.csv")]).astype(int)
    names = {i: [l.strip() for l in fetch(RAW + f"{i}_featname.csv").decode().splitlines() if l.strip()] for i in (1, 2)}
    assert X[1].shape == (875, 1000) and len(names[1]) == 1000 and len(y) == 875, "unexpected upstream file layout"

    groups = defaultdict(list)
    for r in range(len(y)):
        key = hashlib.md5(np.round(X[1][r], 6).tobytes() + np.round(X[2][r], 6).tobytes()).hexdigest()
        groups[key].append(r)
    keep, dropped_conflict, dropped_dup = [], 0, 0
    for rows in groups.values():
        if len(set(y[rows])) > 1:
            dropped_conflict += len(rows)
        else:
            keep.append(rows[0])
            dropped_dup += len(rows) - 1
    keep = np.sort(np.array(keep))

    ids = [f"S{r:04d}" for r in keep]
    mrna_genes = [n.split("|")[0].upper() for n in names[1]]
    ok = [i for i, g in enumerate(mrna_genes) if g not in ("?", "")]
    mrna = pd.DataFrame(X[1][np.ix_(keep, ok)], index=ids, columns=[mrna_genes[i] for i in ok])
    mrna = mrna.loc[:, ~mrna.columns.duplicated()]
    meth = pd.DataFrame(X[2][keep], index=ids, columns=[n.upper() for n in names[2]])
    meth = meth.loc[:, ~meth.columns.duplicated()]
    labels = pd.DataFrame({"label": y[keep]}, index=ids)
    mrna.to_csv(os.path.join(args.out, "mrna.csv.gz"))
    meth.to_csv(os.path.join(args.out, "methylation.csv.gz"))
    labels.to_csv(os.path.join(args.out, "labels.csv"))

    z = zipfile.ZipFile(io.BytesIO(fetch(REACTOME)))
    gmt = z.read(z.namelist()[0])
    open(os.path.join(args.out, "reactome.gmt"), "wb").write(gmt)

    report = {"n_raw": int(len(y)), "n_kept": int(len(keep)), "rows_dropped_label_conflict": int(dropped_conflict),
              "rows_dropped_consistent_duplicate": int(dropped_dup),
              "class_counts_raw": np.bincount(y).tolist(), "class_counts_clean": np.bincount(y[keep]).tolist(),
              "n_mrna_genes": int(mrna.shape[1]), "n_methylation_genes": int(meth.shape[1])}
    json.dump(report, open(os.path.join(args.out, "cleaning_report.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Turn the STRING v11.0 combined-score matrix (related-sciences/string-protein-network, CC BY 4.0) into a gene edge list.

Inputs (download once; the repo stores them with Git LFS, fetch from the media host):
  https://media.githubusercontent.com/media/related-sciences/string-protein-network/master/data/score-matrices/combined_score.sparse.npz
  https://media.githubusercontent.com/media/related-sciences/string-protein-network/master/data/string-downloads/9606.protein.info.v11.0.txt.gz
Row/column order of the matrix = order of the protein.info table (stated in that repo's README; checked below with
known interacting pairs). Output: gene symbol pairs with combined score >= --min-score (STRING scale 0-1000).
Several proteins can share a symbol: the maximum score over their proteins is kept. Pairs are undirected.

Usage: python scripts/prepare_string.py --dir data/string --min-score 700
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

CHECK_HIGH = [("TP53", "MDM2"), ("ESR1", "NCOA1"), ("ERBB2", "GRB7"), ("CCNB1", "CDK1")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/string")
    ap.add_argument("--min-score", type=int, default=700)
    a = ap.parse_args()
    m = sp.load_npz(os.path.join(a.dir, "combined_score.sparse.npz")).tocsr()
    info = pd.read_csv(os.path.join(a.dir, "9606.protein.info.v11.0.txt.gz"), sep="\t")
    assert m.shape[0] == m.shape[1] == len(info)
    names = info["preferred_name"].astype(str).str.upper().to_numpy()
    first = {}
    for i, n in enumerate(names):
        first.setdefault(n, i)
    # ordering check: pairs that must interact strongly, and symmetry
    sc = {p: m[first[p[0]], first[p[1]]] for p in CHECK_HIGH if p[0] in first and p[1] in first}
    print("known pairs (expect high):", sc)
    assert sum(v >= 700 for v in sc.values()) >= 3, "matrix order does not match protein.info"
    assert abs(m - m.T).max() == 0, "matrix is not symmetric"
    tri = sp.triu(m, k=1).tocoo()
    keep = tri.data >= a.min_score
    df = pd.DataFrame({"a": names[tri.row[keep]], "b": names[tri.col[keep]], "score": tri.data[keep].astype(int)})
    df = df[df.a != df.b]
    df["a"], df["b"] = np.minimum(df.a, df.b), np.maximum(df.a, df.b)
    df = df.groupby(["a", "b"], as_index=False)["score"].max()
    out = os.path.join(a.dir, f"string_v11_edges_ge{a.min_score}.csv.gz")
    df.to_csv(out, index=False)
    print(f"{len(df)} gene pairs, {len(set(df.a) | set(df.b))} genes -> {out}")


if __name__ == "__main__":
    main()

import gzip

import numpy as np
import pandas as pd
import pytest

from omicsgraph.data.loaders import build_dataset, read_edge_list, read_gmt, read_table


@pytest.fixture
def files(tmp_path):
    rng = np.random.RandomState(0)
    samples = [f"S{i}" for i in range(30)]
    genes = ["tp53", "brca1", "egfr", "myc", "kras", "pten", "only_in_expr"]
    expr = pd.DataFrame(rng.randn(30, 7), index=samples, columns=genes)
    meth = pd.DataFrame(rng.rand(30, 6), index=samples[::-1], columns=[g.upper() for g in genes[:6]])
    meth.loc["S3", "TP53"] = np.nan                              # one gap -> imputed
    labels = pd.Series(["tumor", "normal"] * 15, index=samples)
    labels["S29"] = np.nan                                         # unlabeled sample is dropped
    expr.to_csv(tmp_path / "expr.csv"); meth.to_csv(tmp_path / "meth.tsv", sep="\t")
    (tmp_path / "edges.tsv").write_text("protein1 protein2 score\nTP53 BRCA1 900\nBRCA1 EGFR 300\nMYC KRAS 800\nTP53 NOT_A_GENE 999\n")
    with gzip.open(tmp_path / "paths.gmt.gz", "wt") as fh:
        fh.write("PW1\tdesc\ttp53\tbrca1\tegfr\n")
        fh.write("PW2\tdesc\tmyc\tkras\tpten\textra\n")
        fh.write("TINY\tdesc\ttp53\n")
    return tmp_path, expr, meth, labels


def test_roundtrip_alignment_and_graph(files):
    d, _, _, labels = files
    omics = {"expr": read_table(str(d / "expr.csv")), "meth": read_table(str(d / "meth.tsv"))}
    edges = read_edge_list(str(d / "edges.tsv"), score_col="score", min_score=500)
    paths = read_gmt(str(d / "paths.gmt.gz"))
    ds, rep = build_dataset(omics, labels, edges=edges, pathways=paths, graph="ppi", min_pathway_genes=3)
    assert ds.X.shape == (29, 6, 2)                    # 29 labelled samples, 6 shared genes
    assert "ONLY_IN_EXPR" not in ds.genes and ds.genes == sorted(ds.genes)
    assert rep["classes"] == ["normal", "tumor"] and set(ds.y) == {0, 1}
    idx = {g: i for i, g in enumerate(ds.genes)}
    got = set(map(tuple, ds.edges.tolist()))
    assert got == {tuple(sorted((idx["TP53"], idx["BRCA1"]))), tuple(sorted((idx["MYC"], idx["KRAS"])))}  # score filter + unknown gene dropped
    assert set(ds.pathways) == {"PW1", "PW2"} and len(ds.pathways["PW2"]) == 3     # TINY and 'extra' dropped
    assert np.isfinite(ds.X).all()


def test_sample_values_follow_the_right_sample_after_alignment(files):
    d, expr, meth, labels = files
    omics = {"expr": expr, "meth": meth}
    ds, _ = build_dataset(omics, labels, pathways={"p": ["TP53", "BRCA1", "EGFR"]}, graph="pathway", min_pathway_genes=3)
    # samples are sorted by id; meth was supplied in reversed order -> check it is re-aligned by id
    names = sorted(labels.dropna().index)
    g = ds.genes.index("BRCA1")
    np.testing.assert_allclose(ds.X[:, g, 0], expr.loc[names, "brca1"].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(ds.X[:, g, 1], meth.loc[names, "BRCA1"].to_numpy(), atol=1e-6)


def test_pathway_graph_and_both(files):
    d, expr, meth, labels = files
    edges = pd.DataFrame({"a": ["MYC"], "b": ["KRAS"]})
    paths = {"p": ["TP53", "BRCA1", "EGFR"]}
    ds_p, _ = build_dataset({"e": expr}, labels, pathways=paths, graph="pathway", min_pathway_genes=3)
    ds_b, _ = build_dataset({"e": expr}, labels, edges=edges, pathways=paths, graph="both", min_pathway_genes=3)
    assert len(ds_p.edges) == 3 and len(ds_b.edges) == 4


def test_median_imputation_and_missing_filter(files):
    d, expr, meth, labels = files
    ds, _ = build_dataset({"m": meth}, labels, graph="pathway", pathways={"p": ["TP53", "BRCA1", "EGFR"]}, min_pathway_genes=3)
    assert np.isfinite(ds.X).all()
    bad = meth.copy(); bad.loc[bad.index[:10], "MYC"] = np.nan             # 10/30 > 20% missing
    ds2, rep = build_dataset({"m": bad}, labels, graph="pathway", pathways={"p": ["TP53", "BRCA1", "EGFR"]}, min_pathway_genes=3)
    assert "MYC" not in ds2.genes and rep["n_genes_after_missing_filter"] == rep["n_genes_shared"] - 1


def test_max_genes_keeps_highest_variance(files):
    d, expr, meth, labels = files
    e = expr.copy(); e["egfr"] *= 50
    ds, _ = build_dataset({"e": e}, labels, pathways={"p": ["TP53", "BRCA1", "EGFR"]}, graph="pathway",
                          min_pathway_genes=3, max_genes=2)
    assert len(ds.genes) == 2 and "EGFR" in ds.genes


def test_errors(files):
    d, expr, meth, labels = files
    with pytest.raises(ValueError):
        build_dataset({"e": expr}, labels, graph="ppi")                     # no edges
    with pytest.raises(ValueError):
        build_dataset({"e": expr}, labels, graph="nonsense")
    with pytest.raises(ValueError):
        build_dataset({"e": expr}, labels.iloc[:5].rename(lambda s: "x" + s), graph="pathway", pathways={"p": ["TP53"]})


def test_union_policy_zero_fills_unmeasured_layer_and_reports_it(files):
    d, expr, meth, labels = files
    omics = {"expr": expr, "meth": meth}                     # expr has ONLY_IN_EXPR, meth lacks it
    ds, rep = build_dataset(omics, labels, pathways={"p": ["TP53", "BRCA1", "EGFR", "ONLY_IN_EXPR"]},
                            graph="pathway", min_pathway_genes=3, gene_policy="union")
    assert "ONLY_IN_EXPR" in ds.genes and ds.X.shape[1] == 7
    g = ds.genes.index("ONLY_IN_EXPR")
    assert (ds.X[:, g, 1] == 0).all()                         # unmeasured layer -> constant 0
    assert ds.X[:, g, 0].std() > 0                            # measured layer kept
    assert rep["absent_fraction"]["meth"] == pytest.approx(1 / 7) and rep["absent_fraction"]["expr"] == 0.0


def test_require_pathway_keeps_only_annotated_genes(files):
    d, expr, meth, labels = files
    ds, rep = build_dataset({"expr": expr}, labels, pathways={"p": ["TP53", "BRCA1", "EGFR"]}, graph="pathway",
                            min_pathway_genes=3, require_pathway=True)
    assert sorted(ds.genes) == ["BRCA1", "EGFR", "TP53"] and rep["n_genes_final"] == 3
    assert len(ds.edges) == 3 and set(ds.pathways) == {"p"}
    with pytest.raises(ValueError):                           # no mapped pathway -> nothing to keep
        build_dataset({"expr": expr}, labels, pathways={"p": ["X1", "X2", "X3"]}, graph="pathway",
                      min_pathway_genes=3, require_pathway=True)


def test_bad_gene_policy_raises(files):
    d, expr, meth, labels = files
    with pytest.raises(ValueError):
        build_dataset({"e": expr}, labels, pathways={"p": ["TP53", "BRCA1", "EGFR"]}, graph="pathway", gene_policy="x")

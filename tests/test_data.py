import numpy as np
import pytest

from omicsgraph.data.dataset import (OmicsDataset, Standardizer, stratified_bootstrap, stratified_split)
from omicsgraph.data.synthetic import SyntheticConfig, make_synthetic


def test_synthetic_shapes_truth_and_determinism(small_cfg):
    a = make_synthetic(small_cfg, 5)
    b = make_synthetic(small_cfg, 5)
    c = make_synthetic(small_cfg, 6)
    assert a.X.shape == (240, 60, 3) and a.X.dtype == np.float32
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.y, b.y)
    assert not np.array_equal(a.X, c.X)
    t = a.truth
    assert t["driver_mask"].sum() == 2 * 3 == len(t["driver_genes"])
    assert len(t["driver_pathways"]) == 2
    # drivers live in the driver pathways
    assert set(t["primary_pathway"][t["driver_genes"]]) == set(t["driver_pathways"].tolist())
    assert 0.8 < t["oracle_auc"] <= 1.0
    assert 0.2 < a.y.mean() < 0.8


def test_observed_graph_is_noisy_version_of_true_graph(small_cfg):
    from dataclasses import replace
    clean = make_synthetic(replace(small_cfg, graph_noise=0.0), 1)
    noisy = make_synthetic(replace(small_cfg, graph_noise=0.5), 1)
    true = set(map(tuple, clean.truth["true_edges"].tolist()))
    assert set(map(tuple, clean.edges.tolist())) == true
    obs = set(map(tuple, noisy.edges.tolist()))
    assert len(noisy.edges) == len(noisy.truth["true_edges"])      # rewiring keeps edge count
    overlap = len(obs & set(map(tuple, noisy.truth["true_edges"].tolist()))) / len(obs)
    assert 0.4 < overlap < 0.6                                       # ~half the edges are still true


def test_drivers_are_informative_in_the_data(small_ds):
    """Driver genes' expression should separate classes more than non-drivers do (sanity of the generator)."""
    X, y, m = small_ds.X[:, :, 0], small_ds.y, small_ds.truth["driver_mask"]
    z = np.abs((X[y == 1].mean(0) - X[y == 0].mean(0)) / X.std(0))
    assert z[m].mean() > z[~m].mean()


def test_config_validation():
    with pytest.raises(ValueError):
        SyntheticConfig(n_genes=61, n_pathways=6).validate()
    with pytest.raises(ValueError):
        SyntheticConfig(loading=1.0).validate()


def test_dataset_validation():
    X = np.zeros((4, 3, 2), dtype=np.float32)
    ok = dict(X=X, y=[0, 1, 0, 1], genes=list("abc"), omics=["p", "q"], edges=np.zeros((0, 2)))
    OmicsDataset(**ok)
    with pytest.raises(ValueError):
        OmicsDataset(**{**ok, "y": [0, 2, 0, 2]})               # non-contiguous labels
    with pytest.raises(ValueError):
        OmicsDataset(**{**ok, "genes": ["a", "a", "b"]})        # duplicate gene ids
    bad = X.copy(); bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        OmicsDataset(**{**ok, "X": bad})
    with pytest.raises(ValueError):
        OmicsDataset(**{**ok, "edges": np.array([[0, 9]])})


def test_subset_genes_reindexes_edges_and_pathways():
    X = np.arange(2 * 4 * 1, dtype=np.float32).reshape(2, 4, 1)
    ds = OmicsDataset(X=X, y=[0, 1], genes=list("abcd"), omics=["o"],
                      edges=np.array([[0, 1], [1, 2], [2, 3]]), pathways={"p": [0, 2, 3]})
    sub = ds.subset_genes(np.array([1, 2, 3]))
    assert sub.genes == ["b", "c", "d"]
    assert set(map(tuple, sub.edges.tolist())) == {(0, 1), (1, 2)}
    assert sub.pathways == {"p": [1, 2]}
    np.testing.assert_array_equal(sub.X, X[:, 1:, :])


def test_stratified_split_disjoint_and_stratified():
    y = np.array([0] * 70 + [1] * 30)
    tr, te = stratified_split(y, 0.3, 0)
    assert len(set(tr) & set(te)) == 0 and len(tr) + len(te) == 100
    assert abs(y[te].mean() - 0.3) < 0.05


def test_bootstrap_has_all_classes_oob_and_is_disjoint():
    y = np.array([0] * 60 + [1] * 40)
    boot, oob = stratified_bootstrap(y, np.random.RandomState(0))
    assert len(boot) == len(y) and len(set(boot) & set(oob)) == 0
    assert set(y[oob]) == {0, 1}
    assert (y[boot] == 1).sum() == 40            # class counts preserved


def test_standardizer_uses_only_fit_data_and_handles_constants():
    rng = np.random.RandomState(0)
    train = rng.normal(5, 2, size=(200, 4, 2)).astype(np.float32)
    train[:, 0, 0] = 3.0                           # constant feature
    s = Standardizer().fit(train)
    out = s.transform(train)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:, 1:, :].mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(out[:, 1:, :].std(0), 1, atol=1e-4)
    assert (out[:, 0, 0] == 0).all()
    test = rng.normal(100, 1, size=(10, 4, 2)).astype(np.float32)
    shifted = s.transform(test)
    np.testing.assert_allclose(shifted, (test - train.mean(0)) / np.where(train.std(0) < 1e-6, 1, train.std(0)), atol=1e-4)


def test_planted_drivers_carry_the_label_signal():
    """Generator validity: a logistic regression on only the planted driver genes should nearly reach the
    oracle AUROC, while the same number of random non-driver genes should be far worse."""
    from dataclasses import replace
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    cfg = SyntheticConfig(n_samples=400, n_genes=60, n_pathways=6, n_driver_pathways=2, drivers_per_pathway=3,
                          noise_sd=(0.3, 0.3, 0.3), effect=5.0, sample_offset_sd=0.0)
    ds = make_synthetic(cfg, 0)
    tr, te = stratified_split(ds.y, 0.3, 0)
    sc = Standardizer().fit(ds.X[tr]); Z = sc.transform(ds.X)
    mask = ds.truth["driver_mask"]
    rnd = np.random.RandomState(0).choice(np.flatnonzero(~mask), size=int(mask.sum()), replace=False)

    def auc_on(cols):
        F = Z[:, cols, :].reshape(len(ds.y), -1)
        lr = LogisticRegression(C=1.0, max_iter=5000).fit(F[tr], ds.y[tr])
        return roc_auc_score(ds.y[te], lr.predict_proba(F[te])[:, 1])

    assert auc_on(np.flatnonzero(mask)) > 0.88
    assert auc_on(rnd) < 0.72

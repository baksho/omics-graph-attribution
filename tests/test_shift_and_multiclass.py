import numpy as np
import pytest

from omicsgraph.data.synthetic import SyntheticConfig, make_synthetic
from omicsgraph.shift import apply_batch_shift


def test_shift_is_identity_at_zero_and_scales_with_strength():
    rng = np.random.RandomState(0)
    Xtr, Xte = rng.randn(200, 30, 3).astype("float32"), rng.randn(50, 30, 3).astype("float32")
    assert apply_batch_shift(Xte, Xtr, 0.0, 1) is Xte
    d1, d2 = apply_batch_shift(Xte, Xtr, 1.0, 1) - Xte, apply_batch_shift(Xte, Xtr, 2.0, 1) - Xte
    np.testing.assert_allclose(d2, 2 * d1, atol=1e-5)
    assert np.allclose(d1, d1[0])                              # same offset for every test row (a batch effect)
    np.testing.assert_allclose(apply_batch_shift(Xte, Xtr, 1.0, 1), apply_batch_shift(Xte, Xtr, 1.0, 1))
    assert not np.allclose(apply_batch_shift(Xte, Xtr, 1.0, 1), apply_batch_shift(Xte, Xtr, 1.0, 2))


def test_binary_generator_unchanged_by_n_classes_option():
    a = make_synthetic(SyntheticConfig(), seed=3)
    b = make_synthetic(SyntheticConfig(n_classes=2), seed=3)
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.y, b.y)


def test_multiclass_generator_planted_truth_is_informative():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    cfg = SyntheticConfig(n_classes=3, n_driver_pathways=6, n_samples=900)
    ds = make_synthetic(cfg, seed=0)
    assert ds.n_classes == 3 and set(np.unique(ds.y)) == {0, 1, 2} and ds.truth["oracle_logit"].shape == (900, 3)
    assert ds.truth["driver_mask"].sum() == 6 * cfg.drivers_per_pathway
    assert 0.75 < ds.truth["oracle_auc"] < 0.99
    tr, te = np.arange(0, 600), np.arange(600, 900)
    def feats(idx, cols): return ds.X[idx][:, cols, :].reshape(len(idx), -1)
    drv = np.flatnonzero(ds.truth["driver_mask"])
    rnd = np.random.RandomState(0).choice(np.flatnonzero(~ds.truth["driver_mask"]), len(drv), replace=False)
    auc = {}
    for name, cols in (("drivers", drv), ("random", rnd)):
        m = LogisticRegression(max_iter=2000, C=0.1).fit(feats(tr, cols), ds.y[tr])
        auc[name] = roc_auc_score(ds.y[te], m.predict_proba(feats(te, cols)), multi_class="ovr", average="macro")
    assert auc["drivers"] > 0.75 and auc["random"] < 0.65


def test_multiclass_validation():
    with pytest.raises(ValueError):
        SyntheticConfig(n_classes=3, n_driver_pathways=2).validate()


def _tiny_cfg(**kw):
    from omicsgraph.config import BenchmarkConfig, default_methods
    dsk = dict(n_samples=120, n_genes=40, n_pathways=4, n_driver_pathways=1, drivers_per_pathway=3)
    dsk.update(kw.pop("ds", {}))
    cfg = BenchmarkConfig(dataset=SyntheticConfig(**dsk),
                          n_datasets=3, n_ensembles=2, ensemble_size=1, top_k=5, ig_steps=4,
                          methods={k: v for k, v in default_methods().items() if k in ("flat_linear", "flat_mlp")}, **kw)
    for s in cfg.methods.values():
        s.train.max_epochs = 15
    return cfg


def test_tuned_resumable_synthetic_benchmark_with_shift_and_significance(tmp_path):
    from omicsgraph.benchmark import run_benchmark, significance_table
    cfg = _tiny_cfg(shift_strengths=[0.0, 2.0])
    grids = {"flat_linear": [{"l2": 1.0}, {"l2": 8.0}], "flat_mlp": [{"l2": 0.03}, {"l2": 0.3}]}
    df = run_benchmark(cfg, str(tmp_path), verbose=False, grids=grids)
    assert len(df) == 6 and {"tuned_l2", "auc_shift_0", "auc_shift_2"} <= set(df.columns)
    assert (df["auc_shift_0"] - df["auc_ens"]).abs().max() < 1e-9          # strength 0 == unshifted evaluation
    z = np.load(tmp_path / "importances.npz")
    assert all(f"d{d}__flat_mlp__ens_importance" in z.files for d in range(3))
    again = run_benchmark(cfg, str(tmp_path), verbose=False, grids=grids)  # resumes, nothing recomputed
    import pandas as pd
    pd.testing.assert_frame_equal(df.reset_index(drop=True), again.reset_index(drop=True), check_like=True, rtol=1e-9)
    sig = significance_table(df, pairs=[("flat_mlp", "flat_linear", "mlp vs linear")])
    assert {"p", "p_holm", "ci_low", "wilcoxon_p"} <= set(sig.columns) and (sig.metric == "auc_shift_2").any()
    assert (sig.p_holm >= sig.p - 1e-12).all()


def test_multiclass_benchmark_runs(tmp_path):
    from omicsgraph.benchmark import run_benchmark
    cfg = _tiny_cfg(ds={"n_classes": 3, "n_driver_pathways": 3, "n_samples": 240})
    cfg.n_datasets = 1
    df = run_benchmark(cfg, str(tmp_path), verbose=False)
    assert len(df) == 2 and df.auc_ens.between(0.3, 1.0).all() and "bacc_ens" in df

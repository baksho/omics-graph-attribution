import numpy as np
import pandas as pd

from omicsgraph.config import BenchmarkConfig, default_methods
from omicsgraph.data.synthetic import SyntheticConfig, make_synthetic
from omicsgraph.real_benchmark import compare, run_repeated_splits, save_summary


def tiny():
    ds = make_synthetic(SyntheticConfig(n_samples=120, n_genes=40, n_pathways=4, n_driver_pathways=1,
                                        drivers_per_pathway=3), seed=0)
    ds.truth.pop("driver_pathways")                      # real data has no pathway truth
    cfg = BenchmarkConfig(n_ensembles=2, ensemble_size=1, top_k=5, ig_steps=4,
                          methods={k: v for k, v in default_methods().items() if k in ("flat_linear", "flat_mlp")})
    for s in cfg.methods.values():
        s.train.max_epochs = 15
    return ds, cfg


def test_repeated_splits_resume_and_compare(tmp_path):
    ds, cfg = tiny()
    df = run_repeated_splits(ds, cfg, str(tmp_path), n_splits=3, verbose=False)
    assert len(df) == 6 and set(df.split) == {0, 1, 2}
    assert {"bacc_ens", "f1macro_ens", "rec_ens_auprc"} <= set(df.columns)
    assert "pathrec_ens_auprc" not in df.columns          # no pathway truth supplied
    assert (tmp_path / "importances" / "split2__flat_mlp.npy").exists()
    again = run_repeated_splits(ds, cfg, str(tmp_path), n_splits=3, verbose=False)   # resumes, no recompute
    pd.testing.assert_frame_equal(df.reset_index(drop=True), again.reset_index(drop=True))
    res = compare(df, pairs=[("flat_mlp", "flat_linear", "mlp vs linear")])
    assert len(res) > 0 and {"p", "p_holm", "ci_low", "ci_high"} <= set(res.columns)
    assert (res.p_holm >= res.p - 1e-12).all()
    save_summary(df, str(tmp_path))
    assert (tmp_path / "significance_nadeau_bengio.csv").exists()


def test_one_se_rule_prefers_regularised_within_one_se():
    from omicsgraph.tuning import one_se_choice
    # candidate 0 best (0.90), candidate 1 within 1 SE of it, candidate 2 clearly worse
    sc = np.array([[0.95, 0.85, 0.90], [0.93, 0.85, 0.89], [0.70, 0.72, 0.71]])   # SE(best) ~ 0.029
    k, mean, se = one_se_choice(sc)
    assert k == 1 and mean[0] > mean[1] > mean[2]
    # a sharp winner: only the best is acceptable
    sc2 = np.array([[0.90, 0.90, 0.90], [0.80, 0.80, 0.80]])
    assert one_se_choice(sc2)[0] == 0


def test_tuning_uses_only_train_rows_and_is_cached(tmp_path):
    from omicsgraph.data.dataset import stratified_split
    from omicsgraph.tuning import apply_overrides, select_config
    ds, cfg = tiny()
    tr, te = stratified_split(ds.y, 0.3, 0)
    spec = cfg.methods["flat_linear"]
    grid = [{"l2": 1.0}, {"l2": 8.0}]
    cache = str(tmp_path / "t.json")
    k, table = select_config(ds, spec, grid, tr, adj_seed=0, cache=cache)
    assert 0 <= k < 2 and len(table) == 2
    k2, _ = select_config(ds, spec, grid, tr, adj_seed=0, cache=cache)       # second call reads the cache
    assert k2 == k
    before = spec.train.l2
    assert apply_overrides(spec, {"l2": 3.5}).train.l2 == 3.5 and spec.train.l2 == before   # original spec untouched
    # permuting the TEST labels cannot change the selection (test rows are never read)
    ds2, _ = tiny()
    ds2.y[te] = np.random.RandomState(0).permutation(ds2.y[te])
    k3, _ = select_config(ds2, spec, grid, tr, adj_seed=0)
    assert k3 == k


def test_tuned_repeated_splits_records_choice(tmp_path):
    ds, cfg = tiny()
    grids = {"flat_linear": [{"l2": 1.0}, {"l2": 8.0}], "flat_mlp": [{"l2": 0.03}, {"l2": 0.3}]}
    df = run_repeated_splits(ds, cfg, str(tmp_path), n_splits=2, verbose=False, grids=grids)
    assert "tuned_l2" in df.columns and set(df.tuned_l2.dropna()) <= {1.0, 8.0, 0.03, 0.3}
    assert (tmp_path / "tuning" / "split1__flat_mlp.json").exists()


def test_load_brca_3omics_roundtrip(tmp_path):
    import pandas as pd
    from omicsgraph.real_benchmark import load_brca_3omics
    rng = np.random.RandomState(0)
    ids = [f"P{i}" for i in range(40)]
    genes = [f"G{i}" for i in range(12)]
    for k in ("mrna", "cna", "methylation"):
        pd.DataFrame(rng.randn(40, 12), index=ids, columns=genes).to_csv(tmp_path / f"{k}.csv.gz")
    pd.DataFrame({"label": [i % 2 for i in range(40)]}, index=ids).to_csv(tmp_path / "labels.csv")
    pd.DataFrame({"a": ["G0", "G1", "G2"], "b": ["G1", "G2", "G3"], "score": [900, 800, 500]}).to_csv(tmp_path / "e.csv.gz", index=False)
    ds, rep = load_brca_3omics(str(tmp_path), str(tmp_path / "e.csv.gz"), proxy_genes=["g1", "G5"])
    assert ds.X.shape == (40, 12, 3) and len(ds.edges) == 3
    assert ds.truth["driver_mask"].sum() == 2 and rep["n_proxy_genes_in_cohort"] == 2


def test_benchmark_runs_without_pathways(tmp_path):
    """A PPI-only dataset (no pathways) must still benchmark: pathway-level metrics are simply absent."""
    ds, cfg = tiny()
    ds.pathways = {}
    df = run_repeated_splits(ds, cfg, str(tmp_path), n_splits=2, verbose=False)
    assert len(df) == 4 and "pathstab_ens_spearman" not in df.columns and df["stab_ens_kuncheva_topk"].notna().all()

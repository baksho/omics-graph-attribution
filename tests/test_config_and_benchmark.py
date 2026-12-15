import numpy as np
import pytest
import yaml

from omicsgraph.benchmark import run_benchmark, summarize
from omicsgraph.config import BenchmarkConfig, config_from_dict, config_to_dict, default_methods, load_config
from omicsgraph.data.synthetic import SyntheticConfig
from omicsgraph.train import TrainConfig


def tiny_cfg():
    cfg = BenchmarkConfig(
        dataset=SyntheticConfig(n_samples=160, n_genes=40, n_pathways=4, n_driver_pathways=2, drivers_per_pathway=3),
        n_datasets=2, n_ensembles=2, ensemble_size=2, top_k=6, ig_steps=8)
    for spec in cfg.methods.values():
        spec.train = TrainConfig(max_epochs=12, patience=4, l1_gate=spec.train.l1_gate)
        spec.hidden = 4
    return cfg


def test_roundtrip_yaml(tmp_path):
    cfg = BenchmarkConfig()
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(config_to_dict(cfg)))
    cfg2 = load_config(str(p))
    assert config_to_dict(cfg2) == config_to_dict(cfg)
    assert isinstance(cfg2.dataset.noise_sd, tuple)


def test_unknown_keys_rejected():
    with pytest.raises(ValueError):
        config_from_dict({"dataset": {"n_gens": 5}})
    with pytest.raises(ValueError):
        config_from_dict({"methods": {"x": {"model": "gnn", "bogus": 1}}})
    with pytest.raises(ValueError):
        config_from_dict({"methods": {"x": {"model": "transformer"}}})
    with pytest.raises(ValueError):
        config_from_dict({"nonsense": 1})


def test_benchmark_end_to_end_smoke(tmp_path):
    cfg = tiny_cfg()
    df = run_benchmark(cfg, str(tmp_path), verbose=False)
    assert set(df.method) == set(default_methods()) and len(df) == 2 * len(cfg.methods)
    for col in ("auc_ens", "stab_ens_spearman", "stab_single_kuncheva_topk", "rec_ens_auprc", "pathrec_ens_auprc"):
        assert df[col].notna().all(), col
    assert ((df["auc_ens"] >= 0) & (df["auc_ens"] <= 1)).all()
    assert (df["ig_completeness_gap"] < 1.0).all()
    assert (tmp_path / "per_dataset_metrics.csv").exists() and (tmp_path / "run_info.json").exists()
    summary, paired = summarize(df)
    assert list(summary.index) == list(cfg.methods)
    assert set(paired["comparison"]) >= {"graph vs no graph", "graph vs node-shuffled graph"}
    assert (paired["n"] == 2).all()
    z = np.load(tmp_path / "importances.npz")
    for d in range(cfg.n_datasets):          # importances are kept for EVERY dataset
        assert z[f"d{d}__gnn__ens_importance"].shape == (2, 40)
        np.testing.assert_allclose(z[f"d{d}__gnn__ens_importance"].sum(1), 1.0, atol=1e-5)
        assert z[f"d{d}__driver_mask"].shape == (40,)


def test_benchmark_is_deterministic(tmp_path):
    cfg = tiny_cfg(); cfg.n_datasets = 1
    cfg.methods = {k: cfg.methods[k] for k in ("flat_linear", "gnn")}
    a = run_benchmark(cfg, str(tmp_path / "a"), verbose=False).drop(columns="seconds")
    b = run_benchmark(cfg, str(tmp_path / "b"), verbose=False).drop(columns="seconds")
    np.testing.assert_allclose(a.drop(columns="method").to_numpy(float), b.drop(columns="method").to_numpy(float), atol=1e-9)


def test_shipped_yaml_matches_code_defaults():
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "benchmark.yaml")
    assert config_to_dict(load_config(path)) == config_to_dict(BenchmarkConfig())

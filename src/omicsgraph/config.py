"""Experiment configuration (dataclasses + YAML loading)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import List, Dict

import yaml

from .data.synthetic import SyntheticConfig
from .train import TrainConfig


@dataclass
class MethodSpec:
    model: str = "gnn"              # gnn | flat_linear | flat_mlp
    graph: str = "observed"         # observed | identity | shuffled   (gnn only)
    hidden: int = 16
    n_layers: int = 2
    dropout: float = 0.2
    gate: bool = False
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        if self.model not in ("gnn", "flat_linear", "flat_mlp"):
            raise ValueError(f"unknown model {self.model!r}")
        if self.graph not in ("observed", "identity", "shuffled"):
            raise ValueError(f"unknown graph {self.graph!r}")


def default_methods() -> Dict[str, MethodSpec]:
    """Hyper-parameters chosen by scripts/tune_hparams.py on a tuning dataset (seed 900).

    The three GNN variants share one setting so they differ only in the graph (or the gate).
    The gate strength l1_gate=0.02 was picked by hand from {0, 0.02, 0.1, 0.2, 0.5, 5} on the same tuning
    dataset as the largest value whose AUROC stayed within ~0.015 of the un-penalised gate.
    """
    gnn_train = dict(lr=5e-3, weight_decay=0.0, l2=0.1)
    return {
        "flat_linear": MethodSpec(model="flat_linear", train=TrainConfig(lr=3e-3, weight_decay=0.0, l2=8.0)),
        "flat_mlp": MethodSpec(model="flat_mlp", hidden=64, dropout=0.2, train=TrainConfig(lr=3e-4, weight_decay=0.0, l2=0.1)),
        "gnn_nograph": MethodSpec(model="gnn", graph="identity", hidden=16, dropout=0.5, train=TrainConfig(**gnn_train)),
        "gnn_shuffled": MethodSpec(model="gnn", graph="shuffled", hidden=16, dropout=0.5, train=TrainConfig(**gnn_train)),
        "gnn": MethodSpec(model="gnn", graph="observed", hidden=16, dropout=0.5, train=TrainConfig(**gnn_train)),
        "gnn_gate": MethodSpec(model="gnn", graph="observed", hidden=16, dropout=0.5, gate=True,
                               train=TrainConfig(l1_gate=0.02, **gnn_train)),
    }


@dataclass
class BenchmarkConfig:
    dataset: SyntheticConfig = field(default_factory=SyntheticConfig)
    n_datasets: int = 3             # independent synthetic datasets (different seeds)
    base_seed: int = 0
    test_size: float = 0.3
    n_ensembles: int = 5            # E independent ensembles ...
    ensemble_size: int = 4          # ... of M bootstrap-trained members each
    top_k: int = 20                 # k for top-k stability / precision@k
    ig_steps: int = 32
    shift_strengths: List[float] = field(default_factory=list)   # test-time batch shift in training SDs (robustness)
    methods: Dict[str, MethodSpec] = field(default_factory=default_methods)


def _build(cls, data: dict):
    """Instantiate a dataclass from a dict, rejecting unknown keys (typos should fail loudly)."""
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def _tuples(d: dict, keys=("noise_sd", "omic_coef")) -> dict:
    d = dict(d)
    for k in keys:
        if k in d:
            d[k] = tuple(d[k])
    return d


def config_from_dict(raw: dict) -> BenchmarkConfig:
    raw = dict(raw)
    ds = _build(SyntheticConfig, _tuples(raw.pop("dataset", {})))
    methods_raw = raw.pop("methods", None)
    cfg = _build(BenchmarkConfig, raw)
    cfg.dataset = ds
    if methods_raw is not None:
        methods = {}
        for name, m in methods_raw.items():
            m = dict(m)
            train = _build(TrainConfig, m.pop("train", {}))
            spec = _build(MethodSpec, m)
            spec.train = train
            spec.validate()
            methods[name] = spec
        cfg.methods = methods
    ds.validate()
    for spec in cfg.methods.values():
        spec.validate()
    return cfg


def load_config(path: str) -> BenchmarkConfig:
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh) or {}
    return config_from_dict(raw)


def config_to_dict(cfg: BenchmarkConfig) -> dict:
    d = asdict(cfg)
    d["dataset"]["noise_sd"] = list(d["dataset"]["noise_sd"])
    d["dataset"]["omic_coef"] = list(d["dataset"]["omic_coef"])
    return d

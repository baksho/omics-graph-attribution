"""Train one ensemble member (bootstrap -> scale -> train -> attribute) and ensembles of them."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

from .attribution import gene_importance, integrated_gradients, omic_importance
from .config import MethodSpec
from .data.dataset import OmicsDataset, Standardizer, stratified_bootstrap
from .data.graph import identity_adjacency, normalized_adjacency, permute_nodes
from .models import FlatLinear, FlatMLP, OmicsGNN
from .train import fit, predict_proba


def make_adjacency(ds: OmicsDataset, kind: str, seed: int) -> torch.Tensor:
    if kind == "observed":
        return normalized_adjacency(ds.n_genes, ds.edges)
    if kind == "identity":
        return identity_adjacency(ds.n_genes)
    if kind == "shuffled":
        rng = np.random.RandomState(seed)
        return normalized_adjacency(ds.n_genes, permute_nodes(ds.edges, ds.n_genes, rng))
    raise ValueError(f"unknown graph kind {kind!r}")


def build_model(spec: MethodSpec, ds: OmicsDataset, adj: Optional[torch.Tensor],
                n_out: Optional[int] = None) -> torch.nn.Module:
    G, C = ds.n_genes, ds.n_omics
    K = ds.n_classes if n_out is None else n_out
    if spec.model == "gnn":
        if adj is None:
            raise ValueError("gnn needs an adjacency")
        return OmicsGNN(G, C, K, adj, hidden=spec.hidden, n_layers=spec.n_layers,
                        dropout=spec.dropout, gate=spec.gate)
    if spec.model == "flat_linear":
        return FlatLinear(G, C, K, gate=spec.gate)
    if spec.model == "flat_mlp":
        return FlatMLP(G, C, K, hidden=spec.hidden, dropout=spec.dropout, gate=spec.gate)
    raise ValueError(f"unknown model {spec.model!r}")


@dataclass
class Member:
    model: torch.nn.Module
    scaler: Standardizer
    best_epoch: int

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return predict_proba(self.model, self.transform(X))

    def attribute(self, X: np.ndarray, n_steps: int = 32):
        """Returns (gene importance (G,), omic share (C,), mean completeness gap)."""
        ig, delta = integrated_gradients(self.model, self.transform(X), n_steps=n_steps, return_delta=True)
        return gene_importance(ig), omic_importance(ig), float(delta.mean())


def train_member(ds: OmicsDataset, spec: MethodSpec, adj: Optional[torch.Tensor],
                 train_idx: np.ndarray, seed: int) -> Member:
    """One bootstrap replicate: resample `train_idx` (stratified), early-stop on the out-of-bag rows.

    The scaler is fit on the bootstrap sample only, and only `train_idx` rows are ever touched,
    so nothing from the held-out test rows can leak into training.
    """
    rng = np.random.RandomState(seed)
    y_tr = ds.y[train_idx]
    boot, oob = stratified_bootstrap(y_tr, rng)
    boot_idx, oob_idx = train_idx[boot], train_idx[oob]
    scaler = Standardizer().fit(ds.X[boot_idx])
    torch.manual_seed(seed)
    model = build_model(spec, ds, adj)
    info = fit(model, scaler.transform(ds.X[boot_idx]), ds.y[boot_idx],
               scaler.transform(ds.X[oob_idx]), ds.y[oob_idx], spec.train)
    return Member(model=model, scaler=scaler, best_epoch=info["best_epoch"])


def train_members(ds: OmicsDataset, spec: MethodSpec, adj: Optional[torch.Tensor],
                  train_idx: np.ndarray, seeds: List[int]) -> List[Member]:
    return [train_member(ds, spec, adj, train_idx, s) for s in seeds]

"""Survival extension: Cox proportional-hazards networks with the same graph / baselines / attribution machinery.

* The network has ONE output, the log-risk r(x); training minimises the Breslow negative partial log-likelihood
  (full batch, ties handled by the Breslow convention), early-stopped on the out-of-bag rows of the bootstrap sample.
* Test metric: Harrell's concordance index (C-index) of the risk score; ensembles average the log-risk.
* Attribution: integrated gradients of the log-risk itself (zero baseline = training-mean profile).
* Hyper-parameters: the same nested inner-CV / 1-SE protocol and the same candidate grids as the classification
  benchmark, scored by inner-fold C-index.
* Synthetic survival data re-use the planted-driver generator: the standardised oracle score is the log-hazard
  (hazard ratio exp(beta) per SD), event times are exponential, with independent exponential censoring.
"""
from __future__ import annotations

import json
import os
import time as _time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from .attribution import gene_importance, integrated_gradients
from .config import MethodSpec
from .data.dataset import OmicsDataset, Standardizer, stratified_bootstrap
from .data.synthetic import SyntheticConfig, make_synthetic
from .pipeline import build_model, make_adjacency
from .attribution import aggregate_ensemble, normalize_importance
from .stability import pairwise_stability, recovery
from .tuning import apply_overrides, one_se_choice
from .train import TrainConfig


# --------------------------------------------------------------------------- loss and metric
def cox_nll(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Breslow negative partial log-likelihood, averaged over events. risk/time/event: (n,)."""
    order = torch.argsort(time, descending=True)
    r, t, e = risk[order], time[order], event[order]
    log_cum = torch.logcumsumexp(r, dim=0)                       # log sum_{j: t_j <= t_i in sort order} exp r_j
    _, inv, counts = torch.unique_consecutive(t, return_inverse=True, return_counts=True)
    last = torch.cumsum(counts, 0) - 1                           # last position of each tie group
    log_risk_set = log_cum[last][inv]                            # the whole tie group shares one risk set (Breslow)
    n_ev = e.sum().clamp(min=1.0)
    return -((r - log_risk_set) * e).sum() / n_ev


def concordance_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """Harrell's C: over pairs (i, j) with event_i = 1 and t_i < t_j, the share with risk_i > risk_j (ties count 1/2)."""
    time, event, risk = (np.asarray(a, float) for a in (time, event, risk))
    ti, tj = time[:, None], time[None, :]
    comparable = (event[:, None] == 1) & (ti < tj)
    if not comparable.any():
        return float("nan")
    ri, rj = risk[:, None], risk[None, :]
    conc = (ri > rj) & comparable
    tie = (ri == rj) & comparable
    return float((conc.sum() + 0.5 * tie.sum()) / comparable.sum())


# --------------------------------------------------------------------------- training
def fit_cox(model: torch.nn.Module, Xtr, ttr, etr, Xva, tva, eva, cfg: TrainConfig) -> Dict[str, float]:
    f32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    xtr, ttr_t, etr_t = f32(Xtr), f32(ttr), f32(etr)
    xva, tva_t, eva_t = f32(Xva), f32(tva), f32(eva)
    gate = getattr(model, "gate", None)
    groups = [{"params": [p for p in model.parameters() if p is not gate], "weight_decay": cfg.weight_decay}]
    if gate is not None:
        groups.append({"params": [gate], "weight_decay": 0.0, "lr": cfg.lr * cfg.gate_lr_mult})
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    weights = [p for p in model.parameters() if p.dim() >= 2]
    best, best_epoch, since = float("inf"), 0, 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(cfg.max_epochs):
        model.train()
        opt.zero_grad()
        loss = cox_nll(model(xtr)[:, 0], ttr_t, etr_t)
        if cfg.l2 > 0.0:
            loss = loss + cfg.l2 * sum((p ** 2).sum() for p in weights)
        if cfg.l1_gate > 0.0:
            loss = loss + cfg.l1_gate * model.gate_penalty()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val = cox_nll(model(xva)[:, 0], tva_t, eva_t).item()
        if val < best - 1e-5:
            best, best_epoch, since = val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return {"best_val_loss": float(best), "best_epoch": int(best_epoch)}


@dataclass
class SurvMember:
    model: torch.nn.Module
    scaler: Standardizer
    best_epoch: int

    def risk(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.model(torch.from_numpy(np.ascontiguousarray(self.scaler.transform(X), dtype=np.float32)))[:, 0].numpy()

    def attribute(self, X: np.ndarray, n_steps: int = 32):
        ig, delta = integrated_gradients(self.model, self.scaler.transform(X), n_steps=n_steps, return_delta=True,
                                         scalar_output=True)
        return gene_importance(ig), float(delta.mean())


def train_surv_member(ds: OmicsDataset, spec: MethodSpec, adj, train_idx: np.ndarray, seed: int) -> SurvMember:
    """Bootstrap (stratified by event) -> scale on the bootstrap rows -> Cox fit, early stop on out-of-bag rows."""
    rng = np.random.RandomState(seed)
    boot, oob = stratified_bootstrap(ds.y[train_idx], rng)
    bi, oi = train_idx[boot], train_idx[oob]
    scaler = Standardizer().fit(ds.X[bi])
    torch.manual_seed(seed)
    model = build_model(spec, ds, adj, n_out=1)
    info = fit_cox(model, scaler.transform(ds.X[bi]), ds.time[bi], ds.y[bi],
                   scaler.transform(ds.X[oi]), ds.time[oi], ds.y[oi], spec.train)
    return SurvMember(model, scaler, info["best_epoch"])


def select_surv_config(ds: OmicsDataset, spec: MethodSpec, grid: Sequence[Dict[str, float]], train_idx: np.ndarray,
                       adj_seed: int, n_folds: int = 3, seed0: int = 50_000, cache: Optional[str] = None):
    """Inner CV on outer-train rows only, score = C-index, 1-SE rule (candidates least -> most regularised)."""
    if cache and os.path.exists(cache):
        blob = json.load(open(cache))
        return blob["chosen"], pd.DataFrame(blob["table"])
    adj = make_adjacency(ds, spec.graph, seed=adj_seed) if spec.model == "gnn" else None
    scores = np.zeros((len(grid), n_folds))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed0)
    for f, (a, b) in enumerate(skf.split(np.zeros(len(train_idx)), ds.y[train_idx])):
        tr, va = train_idx[a], train_idx[b]
        for c, ov in enumerate(grid):
            m = train_surv_member(ds, apply_overrides(spec, ov), adj, tr, seed=seed0 + f)
            scores[c, f] = concordance_index(ds.time[va], ds.y[va], m.risk(ds.X[va]))
    chosen, mean, se = one_se_choice(scores)
    table = pd.DataFrame({"candidate": range(len(grid)), "overrides": [json.dumps(g) for g in grid],
                          "mean_auc": mean, "se": se, "chosen": [i == chosen for i in range(len(grid))]})
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump({"chosen": chosen, "table": table.to_dict("list")}, open(cache, "w"), default=float)
    return chosen, table


def run_surv_method(ds: OmicsDataset, spec: MethodSpec, train_idx, test_idx, unit_idx: int, n_ens: int, n_mem: int,
                    k: int, ig_steps: int, adj_seed: int) -> Tuple[Dict[str, float], np.ndarray]:
    t0 = _time.time()
    adj = make_adjacency(ds, spec.graph, seed=adj_seed) if spec.model == "gnn" else None
    Xte, tte, ete = ds.X[test_idx], ds.time[test_idx], ds.y[test_idx]
    risks, imps, gaps = [], [], []
    for j in range(n_ens * n_mem):
        m = train_surv_member(ds, spec, adj, train_idx, seed=10_000 * (unit_idx + 1) + j)
        risks.append(m.risk(Xte))
        gi, gap = m.attribute(Xte, n_steps=ig_steps)
        imps.append(normalize_importance(gi))
        gaps.append(gap)
    ens_r = [np.mean(risks[e * n_mem:(e + 1) * n_mem], axis=0) for e in range(n_ens)]
    ens_i = [aggregate_ensemble(imps[e * n_mem:(e + 1) * n_mem]) for e in range(n_ens)]
    out = {"cindex_single": float(np.mean([concordance_index(tte, ete, r) for r in risks])),
           "cindex_ens": float(np.mean([concordance_index(tte, ete, r) for r in ens_r])),
           "ig_completeness_gap": float(np.mean(gaps)), "seconds": _time.time() - t0}
    for tag, vecs in (("single", imps), ("ens", ens_i)):
        for key, val in pairwise_stability(vecs, k).items():
            out[f"stab_{tag}_{key}"] = val
    if ds.truth is not None and "driver_mask" in ds.truth:
        for tag, vecs in (("single", imps), ("ens", ens_i)):
            rec = [recovery(v, ds.truth["driver_mask"], k) for v in vecs]
            out[f"rec_{tag}_auprc"] = float(np.mean([r["auprc"] for r in rec]))
    return out, np.array(ens_i)


# --------------------------------------------------------------------------- data
def make_synthetic_survival(cfg: SyntheticConfig, seed: int, beta: float = 1.0, target_event_rate: float = 0.5
                            ) -> OmicsDataset:
    """Planted-driver data with a survival outcome. Log-hazard = beta * standardised oracle score; T ~ Exp(exp(lh));
    censoring C ~ Exp(rate) with the rate chosen so that about `target_event_rate` of the patients have events."""
    base = make_synthetic(cfg, seed)
    score = base.truth["oracle_logit"] / cfg.effect                     # standardised, unit variance
    rng = np.random.RandomState(seed + 4242)
    lh = beta * score
    t_event = rng.exponential(1.0 / np.exp(lh))
    lo, hi = 1e-4, 1e4
    for _ in range(60):                                                  # bisection on the censoring rate
        mid = np.sqrt(lo * hi)
        p_ev = np.mean(np.exp(-mid * t_event))                           # P(T <= C | T) = exp(-rate * T), C ~ Exp(rate)
        lo, hi = (lo, mid) if p_ev < target_event_rate else (mid, hi)    # a higher rate means fewer events
    t_cens = rng.exponential(1.0 / mid, size=len(t_event))
    time = np.minimum(t_event, t_cens)
    event = (t_event <= t_cens).astype(np.int64)
    truth = dict(base.truth)
    truth["oracle_cindex"] = concordance_index(time, event, lh)
    return OmicsDataset(X=base.X, y=event, genes=base.genes, omics=base.omics, edges=base.edges,
                        pathways=base.pathways, truth=truth, time=time)


def survival_split(event: np.ndarray, test_size: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    tr, te = train_test_split(np.arange(len(event)), test_size=test_size, stratify=event, random_state=seed)
    return np.sort(tr), np.sort(te)

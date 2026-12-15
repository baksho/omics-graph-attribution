"""Full-batch training with early stopping on a held-out (out-of-bag) set."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class TrainConfig:
    lr: float = 5e-3
    weight_decay: float = 1e-3    # AdamW decoupled decay
    l2: float = 0.0               # coupled ridge penalty  l2 * sum(w^2)  over weight tensors (dim >= 2), added to the loss
    max_epochs: int = 300
    patience: int = 25
    gate_lr_mult: float = 20.0    # gate learning-rate multiplier (the gate must move far enough within early-stopped training)
    l1_gate: float = 0.0          # weight of mean|gate| penalty (only used if the model has a gate)


def fit(model: nn.Module, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray,
        cfg: TrainConfig) -> Dict[str, float]:
    """Train in place; restores the parameters of the best-validation-loss epoch.

    Weight decay is applied to everything except the gene gate (the gate has its
    own L1 penalty; decaying it toward 0 as well would double-count).
    """
    xtr = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    ytr_t = torch.from_numpy(np.asarray(ytr, dtype=np.int64))
    xva = torch.from_numpy(np.ascontiguousarray(Xva, dtype=np.float32))
    yva_t = torch.from_numpy(np.asarray(yva, dtype=np.int64))

    gate = getattr(model, "gate", None)
    decay = [p for p in model.parameters() if p is not gate]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}]
    if gate is not None:
        groups.append({"params": [gate], "weight_decay": 0.0, "lr": cfg.lr * cfg.gate_lr_mult})
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    weights = [p for p in model.parameters() if p.dim() >= 2]

    best = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    since = 0
    for epoch in range(cfg.max_epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(xtr), ytr_t)
        if cfg.l2 > 0.0:
            loss = loss + cfg.l2 * sum((p ** 2).sum() for p in weights)
        if cfg.l1_gate > 0.0:
            loss = loss + cfg.l1_gate * model.gate_penalty()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val = F.cross_entropy(model(xva), yva_t).item()
        if val < best - 1e-5:
            best, best_epoch, since = val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return {"best_val_loss": float(best), "best_epoch": int(best_epoch), "epochs_run": int(epoch + 1)}


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size], dtype=np.float32))
        out.append(torch.softmax(model(xb), dim=1).numpy())
    return np.concatenate(out, axis=0)

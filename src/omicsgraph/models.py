"""Models. All take x of shape (B, G, C) and return logits (B, K).

* OmicsGNN      -- gene-graph message passing with a per-gene readout.
* FlatLinear    -- logistic regression on the flattened (G*C) features.
* FlatMLP       -- one-hidden-layer MLP on the flattened features.

The graph is *not* a registered buffer on purpose: it is a fixed input of the
experiment, not a learned state, and keeping it out of state_dict makes
'restore best epoch' a pure parameter restore.
"""
from __future__ import annotations

import math
from typing import Optional

import warnings

import torch
from torch import nn

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")


def propagate(adj: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Apply a sparse (G, G) operator along the gene axis of h: (B, G, d) -> (B, G, d)."""
    B, G, d = h.shape
    flat = h.permute(1, 0, 2).reshape(G, B * d)
    out = torch.sparse.mm(adj, flat)
    return out.reshape(G, B, d).permute(1, 0, 2)


class _SpMM(torch.autograd.Function):
    """A @ x for a fixed sparse A with a precomputed transpose: torch's own sparse backward re-transposes A on every
    call, which dominated training time. Forward and gradient are identical to `propagate` (tested)."""

    @staticmethod
    def forward(ctx, A, At, x):
        ctx.At = At
        return A @ x

    @staticmethod
    def backward(ctx, g):
        return None, None, ctx.At @ g


def propagate_fast(A: torch.Tensor, At: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Same result as `propagate(adj, h)` where A = adj and At = adj^T, both as CSR tensors."""
    B, G, d = h.shape
    flat = h.permute(1, 0, 2).reshape(G, B * d)
    return _SpMM.apply(A, At, flat).reshape(G, B, d).permute(1, 0, 2)


class FastDropout(nn.Module):
    """Inverted dropout whose mask comes from `rand_like` (about 2x faster than bernoulli_ on CPU for large tensors)."""

    def __init__(self, p: float):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("dropout p must be in [0, 1)")
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        return x * ((torch.rand_like(x) >= self.p).to(x.dtype) / (1.0 - self.p))


class _Base(nn.Module):
    gate: Optional[nn.Parameter]

    def _apply_gate(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate is not None:
            x = x * self.gate.view(1, -1, 1)
        return x

    def gate_penalty(self) -> torch.Tensor:
        """Mean |gate|: L1 push toward switching whole genes off (0 if no gate)."""
        if self.gate is None:
            return torch.zeros(())
        return self.gate.abs().mean()


class OmicsGNN(_Base):
    """Per-gene embedding of the C omic values -> `n_layers` graph-convolution layers -> per-gene readout.

    Layer:  h <- GELU( W_self h + W_nb (A_hat h) ),  A_hat = D^-1/2 (A+I) D^-1/2.
    Readout: logits = sum_g R_g^T h_g + b, with a separate R_g for every gene, so
    each gene has an additive contribution to the logit (interpretable, and
    gene identity is preserved even though the conv weights are shared).
    With `adj` = identity the model has no cross-gene communication (control).
    """

    def __init__(
        self,
        n_genes: int,
        n_omics: int,
        n_classes: int,
        adj: torch.Tensor,
        hidden: int = 16,
        n_layers: int = 2,
        dropout: float = 0.2,
        gate: bool = False,
    ):
        super().__init__()
        if adj.shape != (n_genes, n_genes):
            raise ValueError("adjacency shape does not match n_genes")
        self.adj = adj
        self.gate = nn.Parameter(torch.ones(n_genes)) if gate else None
        self.inp = nn.Linear(n_omics, hidden)
        self.self_lin = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layers)])
        self.nb_lin = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.drop = FastDropout(dropout)
        coo = adj.coalesce()
        self._A = coo.to_sparse_csr()                      # not parameters: plain tensors, excluded from state_dict
        self._At = coo.t().coalesce().to_sparse_csr()
        self.readout = nn.Parameter(torch.randn(n_genes, hidden, n_classes) / math.sqrt(n_genes * hidden))
        self.bias = nn.Parameter(torch.zeros(n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._apply_gate(x)
        h = self.act(self.inp(x))
        for self_lin, nb_lin in zip(self.self_lin, self.nb_lin):
            h = self.act(self_lin(h) + nb_lin(propagate_fast(self._A, self._At, h)))
            h = self.drop(h)
        return torch.einsum("bgd,gdk->bk", h, self.readout) + self.bias


class FlatLinear(_Base):
    def __init__(self, n_genes: int, n_omics: int, n_classes: int, gate: bool = False):
        super().__init__()
        self.gate = nn.Parameter(torch.ones(n_genes)) if gate else None
        self.lin = nn.Linear(n_genes * n_omics, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(self._apply_gate(x).flatten(1))


class FlatMLP(_Base):
    def __init__(self, n_genes: int, n_omics: int, n_classes: int, hidden: int = 64,
                 dropout: float = 0.2, gate: bool = False):
        super().__init__()
        self.gate = nn.Parameter(torch.ones(n_genes)) if gate else None
        self.net = nn.Sequential(
            nn.Linear(n_genes * n_omics, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self._apply_gate(x).flatten(1))

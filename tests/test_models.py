import numpy as np
import pytest
import torch

from omicsgraph.data.graph import identity_adjacency, normalized_adjacency
from omicsgraph.models import FlatLinear, FlatMLP, OmicsGNN, propagate


def path_adj(n):
    return normalized_adjacency(n, np.array([[i, i + 1] for i in range(n - 1)]))


def test_propagate_sparse_equals_dense():
    torch.manual_seed(0)
    adj = path_adj(9)
    h = torch.randn(4, 9, 5)
    ref = torch.einsum("ij,bjd->bid", adj.to_dense(), h)
    torch.testing.assert_close(propagate(adj, h), ref, atol=1e-6, rtol=1e-5)


def test_propagate_gradient_flows():
    adj = path_adj(6)
    h = torch.randn(3, 6, 2, requires_grad=True)
    propagate(adj, h).pow(2).sum().backward()
    ref = h.detach().clone().requires_grad_(True)
    torch.einsum("ij,bjd->bid", adj.to_dense(), ref).pow(2).sum().backward()
    torch.testing.assert_close(h.grad, ref.grad, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("make", [
    lambda G: OmicsGNN(G, 3, 2, path_adj(G)),
    lambda G: FlatLinear(G, 3, 2),
    lambda G: FlatMLP(G, 3, 2),
    lambda G: OmicsGNN(G, 3, 3, path_adj(G), gate=True),
])
def test_forward_shapes_and_eval_determinism(make):
    G = 10
    m = make(G).eval()
    x = torch.randn(5, G, 3)
    out = m(x)
    assert out.shape[0] == 5 and torch.isfinite(out).all()
    torch.testing.assert_close(out, m(x))


def test_samples_are_independent_in_eval_mode():
    """Required for IG's batched gradient trick: output i must not depend on sample j."""
    m = OmicsGNN(10, 3, 2, path_adj(10)).eval()
    x = torch.randn(6, 10, 3)
    full = m(x)
    single = torch.cat([m(x[i:i + 1]) for i in range(6)])
    torch.testing.assert_close(full, single, atol=1e-5, rtol=1e-4)


def _cross_gene_dependence(model, i, j, G=12):
    """|d(grad of logit wrt x_i)/d x_j| -- non-zero iff genes i and j interact in the model."""
    torch.manual_seed(1)
    x = torch.randn(1, G, 3)

    def grad_i(xx):
        xx = xx.clone().requires_grad_(True)
        model(xx)[0, 0].backward()
        return xx.grad[0, i].clone()

    x2 = x.clone()
    x2[0, j] += 1.0
    return (grad_i(x) - grad_i(x2)).abs().max().item()


def test_receptive_field_of_gnn_follows_the_graph():
    """2 conv layers on a path graph: genes interact only if they are <= 4 hops apart."""
    G = 12
    torch.manual_seed(0)
    m = OmicsGNN(G, 3, 2, path_adj(G), n_layers=2, dropout=0.0)
    with torch.no_grad():
        m.readout.normal_(0, 0.5)               # make every gene's readout matter
    m.eval()
    assert _cross_gene_dependence(m, 0, 2) > 1e-6     # 2 hops
    assert _cross_gene_dependence(m, 0, 4) > 1e-6     # 4 hops: share a gene within 2 hops of both
    assert _cross_gene_dependence(m, 0, 5) == 0.0     # 5 hops: no gene within 2 of both
    assert _cross_gene_dependence(m, 0, 11) == 0.0


def test_identity_graph_gnn_is_additive_over_genes():
    """With no graph the logit is a sum of per-gene functions: no gene-gene interaction at all."""
    G = 12
    torch.manual_seed(0)
    m = OmicsGNN(G, 3, 2, identity_adjacency(G), dropout=0.0)
    with torch.no_grad():
        m.readout.normal_(0, 0.5)
    m.eval()
    for j in range(1, G):
        assert _cross_gene_dependence(m, 0, j) == 0.0


def test_gate_scales_input_and_penalty():
    m = FlatLinear(4, 2, 2, gate=True)
    with torch.no_grad():
        m.gate.copy_(torch.tensor([1.0, 0.0, 2.0, 1.0]))
    x = torch.randn(3, 4, 2)
    x0 = x.clone(); x0[:, 1] = 99.0       # gene 1 is gated off, so changing it must not matter
    m.eval()
    torch.testing.assert_close(m(x), m(torch.where(torch.arange(4).view(1, 4, 1) == 1, x0, x)))
    assert m.gate_penalty().item() == pytest.approx(1.0)
    assert FlatLinear(4, 2, 2).gate_penalty().item() == 0.0


def test_adjacency_shape_mismatch_raises():
    with pytest.raises(ValueError):
        OmicsGNN(5, 3, 2, path_adj(6))


def test_fast_propagation_matches_reference_forward_and_gradient():
    import torch
    from omicsgraph.models import propagate, propagate_fast
    torch.manual_seed(0)
    G = 30
    edges = np.array([[0, 1], [1, 2], [2, 7], [5, 9], [9, 20], [3, 29]])      # includes an isolated-looking tail
    adj = normalized_adjacency(G, edges).coalesce()
    A, At = adj.to_sparse_csr(), adj.t().coalesce().to_sparse_csr()
    h = torch.randn(6, G, 4, requires_grad=True)
    w = torch.randn(6, G, 4)
    ref = propagate(adj, h); (ref * w).sum().backward(); g_ref = h.grad.clone(); h.grad = None
    fast = propagate_fast(A, At, h); (fast * w).sum().backward()
    torch.testing.assert_close(fast, ref)
    torch.testing.assert_close(h.grad, g_ref)


def test_fast_dropout_statistics_and_eval_identity():
    import torch
    from omicsgraph.models import FastDropout
    torch.manual_seed(0)
    d = FastDropout(0.5)
    x = torch.ones(200000)
    y = d(x)
    assert abs((y == 0).float().mean().item() - 0.5) < 0.01          # drops about p
    assert abs(y.mean().item() - 1.0) < 0.02                        # inverted scaling keeps the mean
    d.eval()
    assert torch.equal(d(x), x)
    with pytest.raises(ValueError):
        FastDropout(1.0)

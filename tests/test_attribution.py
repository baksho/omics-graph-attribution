import numpy as np
import pytest
import torch

from omicsgraph.attribution import (_margin, aggregate_ensemble, gene_importance, integrated_gradients,
                                    normalize_importance, omic_importance, pathway_scores)
from omicsgraph.data.graph import normalized_adjacency
from omicsgraph.models import FlatLinear, OmicsGNN


def trained_like_gnn(G=14, K=2, seed=0):
    torch.manual_seed(seed)
    adj = normalized_adjacency(G, np.array([[i, i + 1] for i in range(G - 1)] + [[0, 5], [3, 9]]))
    m = OmicsGNN(G, 3, K, adj, dropout=0.0)
    with torch.no_grad():
        m.readout.normal_(0, 0.4)           # untrained default is near-zero; make the function non-trivial
    return m.eval()


def test_ig_of_linear_model_is_exactly_weight_times_input():
    torch.manual_seed(0)
    m = FlatLinear(6, 2, 2).eval()
    X = np.random.RandomState(0).randn(5, 6, 2).astype(np.float32)
    ig = integrated_gradients(m, X, n_steps=4)
    cls = m(torch.from_numpy(X)).argmax(1)
    W = m.lin.weight.detach()                           # (K, G*C)
    K = W.shape[0]
    for i in range(5):
        c = int(cls[i])
        w_margin = W[c] - (W.sum(0) - W[c]) / (K - 1)
        np.testing.assert_allclose(ig[i].ravel(), w_margin.numpy() * X[i].ravel(), atol=1e-5)


@pytest.mark.parametrize("K", [2, 4])
def test_ig_completeness_for_nonlinear_gnn(K):
    m = trained_like_gnn(K=K)
    X = np.random.RandomState(1).randn(8, 14, 3).astype(np.float32)
    ig, delta = integrated_gradients(m, X, n_steps=400, return_delta=True)
    with torch.no_grad():
        logits0 = m(torch.zeros(8, 14, 3)); logits = m(torch.from_numpy(X))
        cls = logits.argmax(1)
        gap = (_margin(logits, cls) - _margin(logits0, cls)).numpy()
    assert np.abs(gap).min() > 1e-3                      # non-degenerate test
    np.testing.assert_allclose(ig.sum((1, 2)), gap, rtol=0, atol=2e-3 * max(1, np.abs(gap).max()))
    assert delta.max() < 5e-3 * max(1, np.abs(gap).max())


def test_ig_converges_with_steps():
    m = trained_like_gnn()
    X = np.random.RandomState(2).randn(4, 14, 3).astype(np.float32)
    ref = integrated_gradients(m, X, n_steps=1000)
    err = [np.abs(integrated_gradients(m, X, n_steps=s) - ref).max() for s in (4, 16, 64)]
    assert err[0] > err[1] > err[2]


def test_ig_zero_input_is_zero_and_batching_does_not_matter():
    m = trained_like_gnn()
    X = np.random.RandomState(3).randn(10, 14, 3).astype(np.float32)
    assert np.abs(integrated_gradients(m, np.zeros((2, 14, 3), np.float32))).max() == 0.0
    a = integrated_gradients(m, X, n_steps=16, batch_size=3)
    b = integrated_gradients(m, X, n_steps=16, batch_size=10)
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_ig_leaves_model_in_eval_and_does_not_change_weights():
    m = trained_like_gnn()
    before = [p.detach().clone() for p in m.parameters()]
    integrated_gradients(m, np.random.randn(3, 14, 3).astype(np.float32), n_steps=4)
    assert not m.training
    for b, p in zip(before, m.parameters()):
        torch.testing.assert_close(b, p)


def test_attribution_localises_on_gene_that_matters():
    """Linear model that only reads gene 2: all attribution mass must sit on gene 2."""
    m = FlatLinear(5, 1, 2).eval()
    with torch.no_grad():
        m.lin.weight.zero_(); m.lin.bias.zero_()
        m.lin.weight[1, 2] = 3.0; m.lin.weight[0, 2] = -3.0
    X = np.random.RandomState(0).randn(20, 5, 1).astype(np.float32)
    imp = gene_importance(integrated_gradients(m, X, n_steps=4))
    assert imp.argmax() == 2 and imp[[0, 1, 3, 4]].max() == 0.0


def test_importance_helpers():
    ig = np.zeros((2, 3, 2)); ig[0, 0] = [1, -1]; ig[1, 0] = [-1, -1]; ig[:, 1, 0] = 0.5
    np.testing.assert_allclose(gene_importance(ig), [2.0, 0.5, 0.0])
    np.testing.assert_allclose(omic_importance(ig).sum(), 1.0)
    assert normalize_importance(np.array([1.0, 3.0])).tolist() == [0.25, 0.75]
    assert normalize_importance(np.zeros(3)).tolist() == [0, 0, 0]
    np.testing.assert_allclose(aggregate_ensemble([np.array([1.0, 1.0]), np.array([0.0, 4.0])]), [0.25, 0.75])
    ps = pathway_scores(np.array([1.0, 2.0, 3.0, 4.0]), {"a": [0, 1], "b": [2, 3]})
    np.testing.assert_allclose(ps, [1.5, 3.5])
    np.testing.assert_allclose(pathway_scores(np.array([1.0, 2.0, 3.0, 4.0]), {"a": [0, 1]}, agg="sum"), [3.0])
    with pytest.raises(ValueError):
        pathway_scores(np.ones(3), {"a": [0]}, agg="max")

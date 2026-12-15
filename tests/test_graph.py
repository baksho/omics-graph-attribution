import numpy as np
import pytest
import torch

from omicsgraph.data.graph import (edges_from_pathways, graph_summary, identity_adjacency,
                                   normalized_adjacency, permute_nodes)
from omicsgraph.data.dataset import canonical_edges


def dense(adj):
    return adj.to_dense().numpy()


def test_symmetric_normalisation_matches_dense_reference():
    n = 6
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    A = np.zeros((n, n))
    for a, b in edges:
        A[a, b] = A[b, a] = 1
    A += np.eye(n)
    d = A.sum(1)
    ref = A / np.sqrt(d[:, None] * d[None, :])
    np.testing.assert_allclose(dense(normalized_adjacency(n, edges)), ref, atol=1e-6)


def test_duplicates_selfpairs_and_direction_are_ignored():
    n = 5
    clean = normalized_adjacency(n, np.array([[0, 1], [2, 3]]))
    messy = normalized_adjacency(n, np.array([[1, 0], [0, 1], [0, 1], [2, 3], [3, 3], [4, 4]]))
    np.testing.assert_allclose(dense(clean), dense(messy), atol=1e-6)


def test_spectrum_bounded_by_one():
    rng = np.random.RandomState(0)
    n = 30
    e = canonical_edges(rng.randint(0, n, size=(80, 2)), n)
    ev = np.linalg.eigvalsh(dense(normalized_adjacency(n, e)))
    assert ev.max() <= 1 + 1e-5 and ev.min() >= -1 - 1e-5


def test_weights_use_max_over_duplicates():
    n = 3
    adj = normalized_adjacency(n, np.array([[0, 1], [1, 0]]), weights=np.array([1.0, 3.0]))
    A = np.array([[1, 3, 0], [3, 1, 0], [0, 0, 1.0]])
    d = A.sum(1)
    np.testing.assert_allclose(dense(adj), A / np.sqrt(d[:, None] * d[None, :]), atol=1e-6)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        normalized_adjacency(3, np.array([[0, 5]]))
    with pytest.raises(ValueError):
        normalized_adjacency(3, np.array([[0, 1]]), weights=np.array([-1.0]))
    with pytest.raises(ValueError):
        normalized_adjacency(3, np.array([[0, 1]]), weights=np.array([1.0, 1.0]))


def test_identity_adjacency_is_identity():
    np.testing.assert_allclose(dense(identity_adjacency(7)), np.eye(7), atol=1e-7)


def test_permute_nodes_preserves_degree_sequence_and_changes_edges():
    rng = np.random.RandomState(1)
    n = 50
    e = canonical_edges(rng.randint(0, n, size=(120, 2)), n)
    p = permute_nodes(e, n, np.random.RandomState(2))
    assert len(p) == len(e)
    deg = lambda x: np.sort(np.bincount(x.ravel(), minlength=n))
    # degree *multiset* is preserved
    assert (deg(e) == deg(p)).all()
    assert not np.array_equal(e, p)


def test_edges_from_pathways_clique_and_size_cap():
    paths = {"a": [0, 1, 2], "b": [2, 3], "big": list(range(10)), "single": [4]}
    e = edges_from_pathways(paths, 10, max_size=5)
    got = set(map(tuple, e.tolist()))
    assert got == {(0, 1), (0, 2), (1, 2), (2, 3)}
    assert len(edges_from_pathways({}, 4)) == 0


def test_graph_summary():
    s = graph_summary(4, np.array([[0, 1], [1, 2]]))
    assert s["n_edges"] == 2 and s["n_isolated"] == 1 and abs(s["mean_degree"] - 1.0) < 1e-9

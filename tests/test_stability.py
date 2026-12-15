import numpy as np
import pytest

from omicsgraph.stability import (jaccard_topk, kuncheva_topk, pairwise_stability, recovery, spearman, top_k)


def test_topk_deterministic_ties():
    v = np.array([1.0, 3.0, 3.0, 2.0])
    assert top_k(v, 2).tolist() == [1, 2]


def test_identical_vectors_are_perfectly_stable():
    v = np.random.RandomState(0).rand(50)
    s = pairwise_stability([v, v.copy(), v.copy()], k=10)
    assert s["spearman"] == pytest.approx(1.0)
    assert s["jaccard_topk"] == 1.0 and s["kuncheva_topk"] == 1.0


def test_disjoint_topk():
    a = np.r_[np.ones(5), np.zeros(15)]
    b = np.r_[np.zeros(15), np.ones(5)]
    assert jaccard_topk(a, b, 5) == 0.0
    assert kuncheva_topk(a, b, 5) < 0            # worse than chance
    assert spearman(a, b) < 0


def test_kuncheva_is_chance_corrected():
    rng = np.random.RandomState(0)
    vals = [kuncheva_topk(rng.rand(200), rng.rand(200), 20) for _ in range(500)]
    assert abs(np.mean(vals)) < 0.02             # ~0 for independent rankings
    # whereas raw Jaccard of random subsets is clearly > 0
    raw = np.mean([jaccard_topk(rng.rand(200), rng.rand(200), 20) for _ in range(500)])
    assert raw > 0.04


def test_kuncheva_known_value():
    a = np.arange(10, dtype=float)               # top-3 = {9,8,7}
    b = np.array([9, 8, 0, 1, 2, 3, 4, 5, 6, 7], dtype=float)   # top-3 = {0,1,9}->  values 9,8,7 at idx 0,1,9
    assert set(top_k(b, 3).tolist()) == {0, 1, 9}
    # overlap r = |{9,8,7} & {0,1,9}| = 1  ->  (1*10 - 9) / (3*7)
    assert kuncheva_topk(a, b, 3) == pytest.approx((10 - 9) / 21)


def test_kuncheva_invalid_k():
    with pytest.raises(ValueError):
        kuncheva_topk(np.arange(5.0), np.arange(5.0), 5)


def test_recovery_perfect_and_worst():
    mask = np.zeros(20, dtype=bool); mask[:4] = True
    r = recovery(np.r_[np.arange(20, 16, -1.0), np.zeros(16)], mask, 4)
    assert r["auprc"] == 1.0 and r["precision_at_k"] == 1.0
    bad = recovery(-np.r_[np.arange(20, 16, -1.0), np.zeros(16)] - np.arange(20) * 1e-3, mask, 4)
    assert bad["precision_at_k"] == 0.0 and bad["auprc"] < 0.3
    with pytest.raises(ValueError):
        recovery(np.arange(5.0), np.zeros(5, dtype=bool), 2)


def test_pairwise_needs_two():
    with pytest.raises(ValueError):
        pairwise_stability([np.arange(5.0)], 2)

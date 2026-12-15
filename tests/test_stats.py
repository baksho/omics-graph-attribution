import numpy as np
import pytest
from scipy import stats as sps

from omicsgraph.stats import holm, nadeau_bengio, paired_test


def test_paired_test_matches_scipy():
    rng = np.random.RandomState(0)
    a, b = rng.randn(12) + 0.5, rng.randn(12)
    r = paired_test(a, b)
    ref = sps.ttest_rel(a, b)
    assert r.t == pytest.approx(ref.statistic) and r.p == pytest.approx(ref.pvalue)
    assert r.ci_low < r.mean_diff < r.ci_high
    assert r.wins == int((a > b).sum())


def test_nadeau_bengio_is_more_conservative_than_plain():
    rng = np.random.RandomState(1)
    a, b = rng.randn(10) * 0.01 + 0.02, np.zeros(10)
    plain, nb = paired_test(a, b), nadeau_bengio(a, b, n_train=500, n_test=200)
    assert nb.p > plain.p and (nb.ci_high - nb.ci_low) > (plain.ci_high - plain.ci_low)
    # the variance factor is exactly 1/R + n_test/n_train
    assert nb.se == pytest.approx(np.sqrt((1 / 10 + 200 / 500) * np.var(a - b, ddof=1)))


def test_nb_controls_false_positives_where_plain_t_does_not():
    """Two equally good methods: per-sample loss differences e_i are iid mean 0 (so H0 holds across datasets).
    Repeated random splits of ONE dataset give correlated per-split differences (mean of e over the test rows);
    the plain paired t-test then rejects far too often, the Nadeau-Bengio test stays near its nominal level."""
    rng = np.random.RandomState(2)
    reps, R, n, nt = 600, 10, 300, 100
    rej_plain = rej_nb = 0
    for _ in range(reps):
        e = rng.randn(n)
        d = [e[rng.permutation(n)[:nt]].mean() for _ in range(R)]
        rej_plain += paired_test(d, np.zeros(R)).p < 0.05
        rej_nb += nadeau_bengio(d, np.zeros(R), n - nt, nt).p < 0.05
    assert rej_plain / reps > 0.20          # plain test is badly liberal
    assert rej_nb / reps < 0.10             # corrected test is close to 5 %


def test_degenerate_and_errors():
    r = paired_test([1, 1, 1], [1, 1, 1])
    assert r.p == 1.0 and r.mean_diff == 0.0
    with pytest.raises(ValueError):
        paired_test([1.0], [0.0])


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_grids_have_equal_budget_and_valid_keys():
    from omicsgraph.config import default_methods
    from omicsgraph.tuning import GRIDS, apply_overrides
    specs = default_methods()
    sizes = {len(v) for k, v in GRIDS.items()}
    assert sizes == {5}
    for name, grid in GRIDS.items():
        for ov in grid:
            spec = apply_overrides(specs[name], ov)         # raises KeyError on an unknown key
            for k, v in ov.items():
                assert (getattr(spec.train, k, None) == v) or (getattr(spec, k, None) == v)


def test_mlp_hidden_override_changes_the_network():
    from omicsgraph.config import default_methods
    from omicsgraph.data.synthetic import SyntheticConfig, make_synthetic
    from omicsgraph.pipeline import build_model
    from omicsgraph.tuning import apply_overrides
    ds = make_synthetic(SyntheticConfig(), 0)
    spec = default_methods()["flat_mlp"]
    n = lambda s: sum(p.numel() for p in build_model(s, ds, None).parameters())
    assert n(apply_overrides(spec, {"hidden": 32})) < n(spec) < n(apply_overrides(spec, {"hidden": 128}))

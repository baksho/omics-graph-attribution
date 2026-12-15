import numpy as np
import pytest
import torch

from omicsgraph.attribution import integrated_gradients
from omicsgraph.config import default_methods
from omicsgraph.data.synthetic import SyntheticConfig
from omicsgraph.pipeline import build_model, make_adjacency
from omicsgraph.survival import (concordance_index, cox_nll, make_synthetic_survival, run_surv_method,
                                 survival_split, train_surv_member)


def _brute_nll(r, t, e):
    tot, n = 0.0, int(e.sum())
    for i in range(len(r)):
        if e[i]:
            risk_set = t >= t[i]                       # Breslow: everyone still at risk at t_i, ties included
            tot += r[i] - np.log(np.exp(r[risk_set]).sum())
    return -tot / n


def test_cox_nll_matches_brute_force_with_ties():
    rng = np.random.RandomState(0)
    t = rng.randint(1, 8, size=40).astype(float)          # many ties on purpose
    e = (rng.uniform(size=40) < 0.6).astype(float)
    r = rng.normal(size=40)
    got = cox_nll(torch.tensor(r), torch.tensor(t), torch.tensor(e)).item()
    assert got == pytest.approx(_brute_nll(r, t, e), rel=1e-10)


def test_cox_nll_gradient_prefers_correct_direction():
    t = torch.tensor([1.0, 2.0, 3.0, 4.0]); e = torch.ones(4)
    good = cox_nll(torch.tensor([3.0, 2.0, 1.0, 0.0]), t, e)     # earlier death = higher risk
    bad = cox_nll(torch.tensor([0.0, 1.0, 2.0, 3.0]), t, e)
    assert good < bad


def test_concordance_matches_brute_force_and_extremes():
    rng = np.random.RandomState(1)
    t = rng.exponential(size=50); e = (rng.uniform(size=50) < 0.7).astype(int); r = rng.normal(size=50)
    num = den = 0.0
    for i in range(50):
        for j in range(50):
            if e[i] and t[i] < t[j]:
                den += 1; num += 1.0 if r[i] > r[j] else 0.5 if r[i] == r[j] else 0.0
    assert concordance_index(t, e, r) == pytest.approx(num / den)
    assert concordance_index(t, e, -t) == 1.0                    # perfectly ordered risk
    assert concordance_index(t, e, t) == 0.0
    assert concordance_index(t, e, np.zeros(50)) == 0.5


def test_synthetic_survival_event_rate_and_oracle_signal():
    ds = make_synthetic_survival(SyntheticConfig(), 3)
    assert ds.time is not None and (ds.time > 0).all() and set(np.unique(ds.y)) == {0, 1}
    assert 0.4 < ds.y.mean() < 0.6
    assert ds.truth["oracle_cindex"] > 0.65
    assert make_synthetic_survival(SyntheticConfig(), 3).time.tolist() == ds.time.tolist()   # deterministic


def test_scalar_ig_completeness_for_risk_output():
    ds = make_synthetic_survival(SyntheticConfig(), 0)
    spec = default_methods()["gnn"]
    adj = make_adjacency(ds, "observed", 0)
    model = build_model(spec, ds, adj, n_out=1).eval()
    X = np.random.RandomState(0).normal(size=(5,) + ds.X.shape[1:]).astype(np.float32)
    ig, delta = integrated_gradients(model, X, n_steps=64, return_delta=True, scalar_output=True)
    assert ig.shape == X.shape and delta.max() < 1e-3
    with torch.no_grad():
        m_x = model(torch.from_numpy(X))[:, 0]; m_0 = model(torch.zeros(5, *X.shape[1:]))[:, 0]
    np.testing.assert_allclose(ig.sum((1, 2)), (m_x - m_0).numpy(), atol=1e-3)


def test_survival_member_learns_and_uses_no_test_rows():
    ds = make_synthetic_survival(SyntheticConfig(), 1)
    tr, te = survival_split(ds.y, 0.3, 1)
    spec = default_methods()["flat_linear"]
    m = train_surv_member(ds, spec, None, tr, seed=0)
    assert concordance_index(ds.time[te], ds.y[te], m.risk(ds.X[te])) > 0.55
    ds2 = make_synthetic_survival(SyntheticConfig(), 1)         # perturb TEST rows only -> identical member
    ds2.X[te] += 5.0; ds2.time[te] *= 2; ds2.y[te] = 1 - ds2.y[te]
    m2 = train_surv_member(ds2, spec, None, tr, seed=0)
    for a, b in zip(m.model.parameters(), m2.model.parameters()):
        assert torch.equal(a, b)


def test_run_surv_method_output_keys():
    ds = make_synthetic_survival(SyntheticConfig(), 2)
    tr, te = survival_split(ds.y, 0.3, 2)
    out, imps = run_surv_method(ds, default_methods()["flat_linear"], tr, te, 0, 2, 2, 20, 8, 0)
    assert {"cindex_ens", "stab_ens_kuncheva_topk", "rec_ens_auprc"} <= set(out) and imps.shape == (2, ds.n_genes)

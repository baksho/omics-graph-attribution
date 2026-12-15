import numpy as np
import pytest
import torch

from omicsgraph.config import MethodSpec
from omicsgraph.data.dataset import stratified_split
from omicsgraph.pipeline import build_model, make_adjacency, train_member
from omicsgraph.data.synthetic import SyntheticConfig
from omicsgraph.train import TrainConfig, fit, predict_proba

SMALL = SyntheticConfig(n_samples=240, n_genes=60, n_pathways=6, n_omics=3, n_driver_pathways=2, drivers_per_pathway=3)


def test_fit_learns_when_signal_is_strong():
    """Easy regime (low measurement noise, steep label slope, no shared offset): every model family must clearly beat chance."""
    from dataclasses import replace
    from sklearn.metrics import roc_auc_score
    from omicsgraph.data.synthetic import make_synthetic
    easy = make_synthetic(replace(SMALL, noise_sd=(0.3, 0.3, 0.3), effect=5.0, n_samples=300,
                                  sample_offset_sd=0.0), seed=0)
    tr, te = stratified_split(easy.y, 0.3, 0)
    cases = (("flat_linear", {}, 0.5), ("flat_mlp", {}, 0.05), ("gnn", {"hidden": 8}, 0.01))
    for model, kw, l2 in cases:
        spec = MethodSpec(model=model, train=TrainConfig(lr=3e-3, weight_decay=0.0, l2=l2, max_epochs=300, patience=30), **kw)
        adj = make_adjacency(easy, "observed", 0) if model == "gnn" else None
        m = train_member(easy, spec, adj, tr, seed=0)
        p = m.predict_proba(easy.X[te])
        assert roc_auc_score(easy.y[te], p[:, 1]) > 0.75, model   # chance 0.5; 6 random features give ~0.62
        assert np.allclose(p.sum(1), 1.0, atol=1e-5)
        assert not m.model.training


def test_fit_restores_best_epoch_weights():
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    X = rng.randn(40, 6, 2).astype(np.float32); y = (X[:, 0, 0] > 0).astype(int)
    Xv = rng.randn(40, 6, 2).astype(np.float32); yv = rng.randint(0, 2, 40)      # pure noise val -> early stop at once
    from omicsgraph.models import FlatLinear
    m = FlatLinear(6, 2, 2)
    info = fit(m, X, y, Xv, yv, TrainConfig(lr=5e-2, max_epochs=100, patience=5))
    # the returned model must have the validation loss of its best epoch, not of the last one
    import torch.nn.functional as F
    with torch.no_grad():
        val = F.cross_entropy(m(torch.from_numpy(Xv)), torch.from_numpy(yv)).item()
    assert val == pytest.approx(info["best_val_loss"], abs=1e-5)
    assert info["epochs_run"] <= 100


def test_member_training_ignores_test_rows(small_ds):
    """Changing test-row features / labels must leave a trained member bit-for-bit unchanged."""
    spec = MethodSpec(model="gnn", hidden=4, train=TrainConfig(max_epochs=15, patience=5))
    tr, te = stratified_split(small_ds.y, 0.3, 0)
    adj = make_adjacency(small_ds, "observed", 0)
    m1 = train_member(small_ds, spec, adj, tr, seed=7)
    import copy
    ds2 = copy.deepcopy(small_ds)
    ds2.X[te] = np.random.RandomState(0).randn(*ds2.X[te].shape) * 100
    ds2.y[te] = 1 - ds2.y[te]
    m2 = train_member(ds2, spec, adj, tr, seed=7)
    for a, b in zip(m1.model.parameters(), m2.model.parameters()):
        assert torch.equal(a, b)
    np.testing.assert_array_equal(m1.scaler.mean_, m2.scaler.mean_)


def test_training_is_reproducible_and_seed_sensitive(small_ds):
    spec = MethodSpec(model="gnn", hidden=4, train=TrainConfig(max_epochs=10, patience=5))
    tr, _ = stratified_split(small_ds.y, 0.3, 0)
    adj = make_adjacency(small_ds, "observed", 0)
    a = train_member(small_ds, spec, adj, tr, seed=1); b = train_member(small_ds, spec, adj, tr, seed=1)
    c = train_member(small_ds, spec, adj, tr, seed=2)
    pa, pb, pc = (list(x.model.parameters()) for x in (a, b, c))
    assert all(torch.equal(x, y) for x, y in zip(pa, pb))
    assert not all(torch.equal(x, y) for x, y in zip(pa, pc))


def test_adjacency_kinds(small_ds):
    obs = make_adjacency(small_ds, "observed", 0).to_dense()
    ident = make_adjacency(small_ds, "identity", 0).to_dense()
    shuf = make_adjacency(small_ds, "shuffled", 0).to_dense()
    assert torch.equal(ident, torch.eye(small_ds.n_genes))
    assert (obs > 0).sum() == (shuf > 0).sum()                  # same number of edges
    assert not torch.equal(obs, shuf)
    s2 = make_adjacency(small_ds, "shuffled", 0).to_dense()
    assert torch.equal(shuf, s2)                                 # deterministic given the seed
    with pytest.raises(ValueError):
        make_adjacency(small_ds, "nope", 0)


def test_build_model_dispatch(small_ds):
    for kind in ("gnn", "flat_linear", "flat_mlp"):
        adj = make_adjacency(small_ds, "observed", 0)
        m = build_model(MethodSpec(model=kind), small_ds, adj)
        assert m(torch.randn(2, small_ds.n_genes, small_ds.n_omics)).shape == (2, small_ds.n_classes)
    with pytest.raises(ValueError):
        build_model(MethodSpec(model="gnn"), small_ds, None)


def test_member_attribute_returns_valid_importance(small_ds):
    spec = MethodSpec(model="gnn", hidden=4, train=TrainConfig(max_epochs=20, patience=5))
    tr, te = stratified_split(small_ds.y, 0.3, 0)
    m = train_member(small_ds, spec, make_adjacency(small_ds, "observed", 0), tr, seed=0)
    gi, om, gap = m.attribute(small_ds.X[te], n_steps=16)
    assert gi.shape == (small_ds.n_genes,) and (gi >= 0).all() and gi.sum() > 0
    assert om.shape == (small_ds.n_omics,) and om.sum() == pytest.approx(1.0)
    assert gap >= 0


def test_linear_baseline_is_competitive_with_sklearn_ridge():
    """Guards against an under-trained baseline: our torch ridge-logistic member must be
    within 0.05 AUROC of sklearn's LogisticRegression on the same standardised bootstrap data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from omicsgraph.data.dataset import stratified_bootstrap, Standardizer
    from omicsgraph.data.synthetic import make_synthetic
    ds = make_synthetic(SyntheticConfig(n_samples=300, n_genes=100, n_pathways=10), seed=11)
    tr, te = stratified_split(ds.y, 0.3, 11)
    spec = MethodSpec(model="flat_linear", train=TrainConfig(lr=3e-3, weight_decay=0.0, l2=2.0, max_epochs=300, patience=30))
    ours, ref = [], []
    for s in range(3):
        m = train_member(ds, spec, None, tr, seed=s)
        ours.append(roc_auc_score(ds.y[te], m.predict_proba(ds.X[te])[:, 1]))
        boot, _ = stratified_bootstrap(ds.y[tr], np.random.RandomState(s))
        b = tr[boot]
        sc = Standardizer().fit(ds.X[b])
        lr = LogisticRegression(C=1e-2, max_iter=3000).fit(sc.transform(ds.X[b]).reshape(len(b), -1), ds.y[b])
        ref.append(roc_auc_score(ds.y[te], lr.predict_proba(sc.transform(ds.X[te]).reshape(len(te), -1))[:, 1]))
    assert np.mean(ours) > np.mean(ref) - 0.05, (np.mean(ours), np.mean(ref))


def test_l2_penalty_shrinks_weights(small_ds):
    tr, _ = stratified_split(small_ds.y, 0.3, 0)
    norms = []
    for l2 in (0.0, 5.0):
        spec = MethodSpec(model="flat_linear", train=TrainConfig(lr=1e-2, weight_decay=0.0, l2=l2, max_epochs=60, patience=60))
        m = train_member(small_ds, spec, None, tr, seed=0)
        norms.append(m.model.lin.weight.norm().item())
    assert norms[1] < 0.5 * norms[0]

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from omicsgraph import report


@pytest.fixture
def captured(monkeypatch):
    figs = []
    real_close = plt.close
    monkeypatch.setattr(report.plt, "close", lambda f=None: (figs.append(f), real_close(f))[0])
    return figs


def _check_style(fig):
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_text().strip():
            continue
        fam = fm.findfont(t.get_fontproperties())
        assert "Serif" in fam or "serif" in fam.lower() or "Liberation" in fam, (t.get_text(), fam)
    for ax in fig.axes:
        assert ax.get_title(loc="left") == "" and ax.get_title(loc="right") == ""
    if fig._suptitle is not None:
        assert fig._suptitle.get_ha() == "center" and fig._suptitle.get_position()[0] == pytest.approx(0.5)


def test_summary_is_serif_with_centred_titles(tmp_path, captured):
    df = pd.DataFrame({"dataset": [0, 1] * 2, "method": ["a"] * 2 + ["b"] * 2,
                       **{c: np.linspace(0.4, 0.8, 4) for c, _ in report.PANELS}})
    report.fig_summary(df, str(tmp_path / "s.png"))
    assert (tmp_path / "s.png").exists() and captured
    _check_style(captured[0])
    assert any(ax.get_title() for ax in captured[0].axes)


def test_importance_maps_for_every_dataset(tmp_path, captured):
    rng = np.random.RandomState(0)
    arrays = {}
    for d in range(3):
        mask = np.zeros(30, bool); mask[:4] = True
        arrays[f"d{d}__driver_mask"] = mask
        arrays[f"d{d}__gnn__ens_importance"] = rng.rand(3, 30)
    np.savez(tmp_path / "imp.npz", **arrays)
    paths = report.fig_importance_maps_all(str(tmp_path / "imp.npz"), ["gnn"], str(tmp_path / "maps"))
    assert len(paths) == 3 and all(p.endswith(f"dataset{i}.png") for i, p in enumerate(paths))
    assert len(captured) == 3
    for f in captured:
        _check_style(f)


def test_sweep_and_forest_style(tmp_path, captured):
    rows = [{"graph_noise": g, "dataset": d, "method": m, "auc_ens": 0.7 + 0.01 * d, "stab_ens_kuncheva_topk": 0.3,
             "rec_ens_auprc": 0.4} for g in (0.0, 0.3) for d in range(3) for m in ("gnn", "gnn_nograph")]
    report.fig_sweep(pd.DataFrame(rows), str(tmp_path / "sw.png"))
    res = pd.DataFrame({"comparison": ["x vs y"] * 2, "metric": ["auc_ens", "bacc_ens"], "mean_diff": [0.02, -0.01],
                        "ci_low": [0.005, -0.04], "ci_high": [0.035, 0.02], "p_holm": [0.01, 0.6]})
    report.fig_forest(res, str(tmp_path / "fo.png"))
    assert (tmp_path / "sw.png").exists() and (tmp_path / "fo.png").exists() and len(captured) == 2
    for f in captured:
        _check_style(f)


def test_method_colour_is_stable_per_method():
    assert report.method_color("gnn") == report.method_color("gnn")
    assert len({report.method_color(m) for m in report.METHOD_ORDER}) == len(report.METHOD_ORDER)


def test_new_figures_are_serif_and_centred(tmp_path, captured):
    import json
    rng = np.random.RandomState(0)
    rows = [{"dataset": d, "method": m, "auc_ens": 0.7, "auc_shift_1": 0.65, "auc_shift_2": 0.6}
            for d in range(3) for m in ("gnn", "flat_linear")]
    report.fig_shift(pd.DataFrame(rows), str(tmp_path / "sh.png"))
    td = tmp_path / "tun"; td.mkdir()
    for d in range(3):
        json.dump({"chosen": 1, "table": {"candidate": [0, 1], "overrides": ['{"l2": 0.1}', '{"l2": 0.3}'],
                                          "mean_auc": [0.7 + 0.01 * d, 0.72], "se": [0.01, 0.01], "chosen": [False, True]}},
                  open(td / f"d{d}__gnn.json", "w"))
    report.fig_tuning(str(td), str(tmp_path / "tu.png"))
    es = pd.DataFrame([{"dataset": d, "method": "gnn", "size": s, "kuncheva": 0.1 * s} for d in range(3) for s in (1, 2, 4)])
    report.fig_ensize(es, str(tmp_path / "es.png"))
    imp = {"gnn": rng.rand(4, 30), "flat_linear": rng.rand(4, 30)}
    report.fig_real_top_genes(imp, [f"G{i}" for i in range(30)], np.arange(30) < 3, str(tmp_path / "tg.png"), top=10)
    res = pd.DataFrame([{"comparison": c, "metric": m, "mean_diff": 0.1, "ci_low": 0.0, "ci_high": 0.2, "p_holm": 0.01}
                        for c in report.HEADLINE_COMPARISONS for m, _ in report.HEADLINE_METRICS])
    report.fig_headline(res, res, str(tmp_path / "hl.png"))
    assert len(captured) == 5 and all((tmp_path / f).exists() for f in ("sh.png", "tu.png", "es.png", "tg.png", "hl.png"))
    for f in captured:
        _check_style(f)

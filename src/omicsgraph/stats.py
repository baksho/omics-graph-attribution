"""Paired significance tests for comparing two methods over repeated splits or independent datasets.

Two situations, two tests:

* Independent datasets (e.g. synthetic cohorts generated with different seeds): the per-dataset differences are
  independent, so a plain paired t-test / Wilcoxon signed-rank test and a t-based CI are valid.
* Repeated random splits of ONE dataset (real cohort): training sets overlap, so the differences are positively
  correlated and the plain paired t-test is far too liberal. `nadeau_bengio` applies the Nadeau & Bengio (2003)
  correction: variance is multiplied by (1/R + n_test/n_train) instead of 1/R.
  What it tests: the difference in expected performance on *new samples from the same population*
  as estimated from this dataset; it does not speak about other cohorts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence

import numpy as np
from scipy import stats as sps


@dataclass
class PairedResult:
    n: int
    mean_diff: float
    sd_diff: float
    se: float
    df: int
    t: float
    p: float
    ci_low: float
    ci_high: float
    wilcoxon_p: Optional[float]
    wins: int
    method: str

    def as_dict(self) -> dict:
        return asdict(self)


def _wilcoxon(d: np.ndarray) -> Optional[float]:
    if np.allclose(d, 0.0) or len(d) < 6:
        return None
    try:
        return float(sps.wilcoxon(d).pvalue)
    except ValueError:
        return None


def _result(d: np.ndarray, var_factor: float, method: str, alpha: float) -> PairedResult:
    n = len(d)
    if n < 2:
        raise ValueError("need at least 2 paired observations")
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = float(np.sqrt(var_factor * sd ** 2))
    df = n - 1
    if se == 0.0:
        t = 0.0 if mean == 0.0 else float(np.sign(mean) * np.inf)
        p = 1.0 if mean == 0.0 else 0.0
    else:
        t = mean / se
        p = float(2 * sps.t.sf(abs(t), df))
    q = float(sps.t.ppf(1 - alpha / 2, df))
    return PairedResult(n=n, mean_diff=mean, sd_diff=sd, se=se, df=df, t=float(t), p=p,
                        ci_low=mean - q * se, ci_high=mean + q * se,
                        wilcoxon_p=_wilcoxon(d), wins=int((d > 0).sum()), method=method)


def paired_test(a: Sequence[float], b: Sequence[float], alpha: float = 0.05) -> PairedResult:
    """a - b over independent units (datasets). Plain paired t-test + t CI + Wilcoxon."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return _result(d, 1.0 / len(d), "paired t (independent datasets)", alpha)


def nadeau_bengio(a: Sequence[float], b: Sequence[float], n_train: int, n_test: int,
                  alpha: float = 0.05) -> PairedResult:
    """a - b over R repeated random train/test splits of one dataset, Nadeau-Bengio corrected t-test and CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return _result(d, 1.0 / len(d) + n_test / n_train, "Nadeau-Bengio corrected resampled t", alpha)


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values for a family of comparisons."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    out, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out

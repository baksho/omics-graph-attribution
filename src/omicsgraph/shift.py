"""Covariate shift between training and test samples (a batch effect), for robustness checks.

Each (gene, omic) feature of the TEST rows gets an additive offset of `strength` training-standard-deviations, with
offsets drawn once per dataset (N(0,1) per feature) and identical for every method. Training rows are untouched, so the
shift is exactly the situation of a model trained on one batch and applied to another.
"""
from __future__ import annotations

import numpy as np


def apply_batch_shift(X_test: np.ndarray, X_train: np.ndarray, strength: float, seed: int) -> np.ndarray:
    if strength == 0.0:
        return X_test
    sd = X_train.std(axis=0)                                   # (G, C)
    xi = np.random.RandomState(seed).normal(size=sd.shape)
    return (X_test + strength * sd * xi).astype(X_test.dtype)

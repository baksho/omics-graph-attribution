"""Small shared metric helpers."""
import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y: np.ndarray, proba: np.ndarray) -> float:
    """AUROC: binary from the positive-class column, otherwise one-vs-rest macro average."""
    if proba.shape[1] == 2:
        return float(roc_auc_score(y, proba[:, 1]))
    return float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))

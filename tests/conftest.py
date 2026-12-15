import numpy as np
import pytest
import torch

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def small_cfg():
    from omicsgraph.data.synthetic import SyntheticConfig
    return SyntheticConfig(n_samples=240, n_genes=60, n_pathways=6, n_omics=3,
                           n_driver_pathways=2, drivers_per_pathway=3)


@pytest.fixture(scope="session")
def small_ds(small_cfg):
    from omicsgraph.data.synthetic import make_synthetic
    return make_synthetic(small_cfg, seed=3)

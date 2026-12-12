"""Reproducible settings used by both OER benchmarks."""
from pathlib import Path
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "composition_activity_dataset.csv"
DATA_SHA256 = "d73e6c21373b8464e72a9b4ae004fdf39bb3d8060355978a55de354f481535c2"
FEATURES = ["Ni [at.%]", "Pd [at.%]", "Pt [at.%]", "Ru [at.%]"]
TARGET = "activity [mA/cm^2 at 1.7V]"
SEEDS = tuple(range(20))
START = 10
BUDGET = 100
SEQUENTIAL_KAPPA = 2.0
BATCH_SIZE = 10
BATCH_DISTANCES = (0.0, 0.05)
BATCH_POLICIES = {
    "Fixed 2": [(2, 10)],
    "Mixed 5/0.1": [(5, 7), (0.1, 3)],
    "Fixed 5": [(5, 10)],
    "Fixed 0.1": [(0.1, 10)],
}


def load_pool():
    if sha256(DATA.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("The input CSV differs from the original Zenodo v2 file.")
    table = pd.read_csv(DATA)
    features = table[FEATURES].to_numpy(dtype=float) / 100
    labels = table[TARGET].to_numpy(dtype=float)
    if len(labels) != 4030 or not np.isfinite(features).all() or not np.isfinite(labels).all():
        raise ValueError("Expected 4,030 finite rows of composition and activity.")
    return features, labels


def fit_gp(features, observed):
    kernel = (
        ConstantKernel(1.0, (1e-2, 1e2)) * Matern(1.0, (0.1, 10.0), nu=1.5)
        + WhiteKernel(1.0, (1e-3, 1e2))
    )
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0)
    return gp.fit(features, np.asarray(observed))

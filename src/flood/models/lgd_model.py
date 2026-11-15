"""
LGD = paid / EAD for a claim that is paid, fitted on claims_lgd.

EAD = building + contents coverage. Only paid claims are used: the PD model
already carries the probability of a paid claim, so
    EL = P(claim | x) * E[paid / EAD | claim, x] * EAD
is exact by the law of total expectation, and no selection correction is
needed. Leaves average values in [0, 1], so predictions stay in [0, 1].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flood.modeling.features import to_matrix
from flood.models.forest import BatchedForest

TABLE = "claims_lgd"
KEY = "claim_id"


def prepare(features: list[str]):
    def _prep(df: pd.DataFrame):
        return to_matrix(df, features), df["lgd"].to_numpy(), np.ones(len(df))
    return _prep


class LGDModel:
    def __init__(self, forest: BatchedForest):
        self.forest = forest

    @property
    def features(self) -> list[str]:
        return self.forest.features

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.forest.predict(X), 0.0, 1.0)

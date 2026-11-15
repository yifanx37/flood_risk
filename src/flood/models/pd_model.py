"""
PD = expected paid-claim frequency per policy-year, fitted on model_cells.

Target  y = claims / exposure        (cell claim rate)
Weight  w = exposure (policy-years)
A squared-error forest with these weights puts the exposure-weighted mean rate
in each leaf, i.e. sum(claims) / sum(exposure), the maximum-likelihood
frequency for that leaf. For rare events (about 1-3% a year) this is
effectively the annual claim probability.

Optional isotonic calibration is fitted on calib_years from binned predictions,
so memory stays flat no matter how many calibration rows there are.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from flood.modeling.features import to_matrix
from flood.models.forest import BatchedForest

TABLE = "model_cells"
KEY = "row_key"


def prepare(features: list[str]):
    def _prep(df: pd.DataFrame):
        df = df[df["exposure"] > 0]
        y = (df["claims"] / df["exposure"]).to_numpy()
        return to_matrix(df, features), y, df["exposure"].to_numpy()
    return _prep


class PDModel:
    def __init__(self, forest: BatchedForest, n_bins: int = 2000):
        self.forest = forest
        self.iso: IsotonicRegression | None = None
        self.edges = np.concatenate([[0.0], np.geomspace(1e-6, 1.0, n_bins), [np.inf]])
        self._acc = None

    @property
    def features(self) -> list[str]:
        return self.forest.features

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.forest.predict(X), 0.0, 1.0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self.predict_raw(X)
        if self.iso is None:
            return raw
        return np.clip(self.iso.predict(raw), 0.0, 1.0)

    # ---- calibration, accumulated batch by batch ----
    def calib_start(self) -> None:
        nb = len(self.edges) - 1
        self._acc = {"w": np.zeros(nb), "claims": np.zeros(nb), "pw": np.zeros(nb)}

    def calib_update(self, df: pd.DataFrame) -> None:
        df = df[df["exposure"] > 0]
        if df.empty:
            return
        p = self.predict_raw(to_matrix(df, self.features))
        idx = np.clip(np.searchsorted(self.edges, p, side="right") - 1, 0, len(self.edges) - 2)
        w = df["exposure"].to_numpy()
        np.add.at(self._acc["w"], idx, w)
        np.add.at(self._acc["claims"], idx, df["claims"].to_numpy())
        np.add.at(self._acc["pw"], idx, p * w)

    def calib_finish(self) -> dict:
        a = self._acc
        keep = a["w"] > 0
        x = a["pw"][keep] / a["w"][keep]
        y = a["claims"][keep] / a["w"][keep]
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
        self.iso.fit(x, y, sample_weight=a["w"][keep])
        ae_before = a["claims"].sum() / max(a["pw"].sum(), 1e-12)
        self._acc = None
        return {"calib_ae_before_calibration": float(ae_before),
                "calib_policy_years": float(a["w"].sum()), "calib_claims": float(a["claims"].sum())}

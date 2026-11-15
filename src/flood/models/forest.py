"""
Random forest fitted batch by batch from DuckDB.

Each batch adds `trees_per_batch` new trees (scikit-learn warm_start), trained on
that batch only. Batches are hash-assigned random slices, so the result is a
forest whose trees each saw a random subset of the data, i.e. ordinary
subsampled bagging. Memory is bounded by one batch, not the whole table.

If there are fewer batches than min_trees / trees_per_batch, the batches are
cycled again (with a new hash seed so each pass reshuffles).
"""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

log = logging.getLogger("flood.forest")

BatchFn = Callable[[int], Iterator[tuple[int, int, pd.DataFrame]]]  # seed -> batches


class BatchedForest:
    def __init__(self, trees_per_batch: int, min_trees: int, max_features, min_samples_leaf: int,
                 max_depth, seed: int, n_jobs: int):
        self.trees_per_batch = int(trees_per_batch)
        self.min_trees = int(min_trees)
        self.model = RandomForestRegressor(
            n_estimators=0, warm_start=True, bootstrap=True, max_features=max_features,
            min_samples_leaf=min_samples_leaf, max_depth=max_depth, random_state=seed,
            n_jobs=n_jobs)
        self.seed = seed
        self.features: list[str] = []

    def fit(self, batches: BatchFn, features: list[str],
            prepare: Callable[[pd.DataFrame], tuple[np.ndarray, np.ndarray, np.ndarray]]) -> "BatchedForest":
        self.features = list(features)
        passes, p = None, 0
        while True:
            for b, nb, df in batches(self.seed + p):
                if passes is None:
                    passes = max(1, math.ceil(self.min_trees / (self.trees_per_batch * nb)))
                    log.info("%d batches x %d trees x %d pass(es) = %d trees", nb,
                             self.trees_per_batch, passes, nb * self.trees_per_batch * passes)
                X, y, w = prepare(df)
                if len(y) == 0:
                    continue
                t0 = time.time()
                self.model.n_estimators += self.trees_per_batch
                self.model.fit(X, y, sample_weight=w)
                log.info("pass %d batch %d/%d: %s rows -> %d trees (%.0fs)", p + 1, b + 1, nb,
                         f"{len(y):,}", self.model.n_estimators, time.time() - t0)
            p += 1
            if passes is None or p >= passes:
                break
        if self.model.n_estimators == 0:
            raise RuntimeError("no training rows: check split years and that ingest ran")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

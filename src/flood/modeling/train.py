"""
Train the PD and LGD forests from DuckDB in batches.

    python -m flood.modeling.train                 # both models
    python -m flood.modeling.train --model pd      # just PD
    python -m flood.modeling.train --batch-rows 200000 --trees-per-batch 5

Writes models/pd_model.joblib, models/lgd_model.joblib, models/metrics.json.
Only train_years are used for fitting; calib_years only for PD calibration;
test_years are never touched here except for the reported metrics.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import joblib
import numpy as np

from flood.modeling import features as F
from flood.config import load_config
from flood.data.db import connect, iter_batches
from flood.modeling.diagnostics import feature_drift
from flood.models import lgd_model, pd_model
from flood.models.forest import BatchedForest

log = logging.getLogger("flood.modeling.train")

PD_EXTRA = ["exposure", "claims", "year"]
LGD_EXTRA = ["lgd", "year"]


def check_split_integrity(con, cfg) -> None:
    """Fail loudly if any row's split label disagrees with its year."""
    for table in ("model_cells", "claims_lgd"):
        for split in ("train", "calib", "test"):
            lo, hi = cfg.years(split)
            bad = con.execute(f"SELECT count(*) FROM {table} WHERE split = '{split}' "
                              f"AND (year < {lo} OR year > {hi})").fetchone()[0]
            if bad:
                raise RuntimeError(f"{table}: {bad} '{split}' rows outside {lo}-{hi}. "
                                   "Config changed since ingest? Rerun `python -m flood.data.ingest`.")


def available_features(con, table: str, wanted: list[str]) -> list[str]:
    cols = {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}
    missing = [f for f in wanted if f not in cols]
    if missing:
        raise RuntimeError(f"{table} lacks feature columns {missing}; rerun ingest")
    return wanted


def make_forest(cfg, section: str, args) -> BatchedForest:
    m = cfg[section]
    return BatchedForest(
        trees_per_batch=args.trees_per_batch or m["trees_per_batch"],
        min_trees=args.min_trees or m["min_trees"], max_features=m["max_features"],
        min_samples_leaf=m["min_samples_leaf"], max_depth=m["max_depth"],
        seed=cfg["seed"], n_jobs=cfg["n_jobs"])


def pd_metrics(con, model: pd_model.PDModel, batch_rows: int) -> dict:
    out = {}
    cols = model.features + PD_EXTRA
    for split in ("train", "calib", "test"):
        acc = dict(w=0.0, claims=0.0, exp=0.0, dev=0.0)
        bins = np.zeros((len(model.edges) - 1, 3))  # w, claims, expected
        for _, _, df in iter_batches(con, "model_cells", cols, f"split = '{split}' AND exposure > 0",
                                     "row_key", batch_rows):
            p = model.predict(F.to_matrix(df, model.features))
            w, c = df["exposure"].to_numpy(), df["claims"].to_numpy()
            mu = np.maximum(p * w, 1e-12)
            acc["w"] += w.sum(); acc["claims"] += c.sum(); acc["exp"] += mu.sum()
            # Poisson deviance: 2 * sum(c log(c/mu) - (c - mu))
            acc["dev"] += float(2 * np.sum(np.where(c > 0, c * np.log(np.maximum(c, 1e-12) / mu), 0) - (c - mu)))
            idx = np.clip(np.searchsorted(model.edges, p, side="right") - 1, 0, len(model.edges) - 2)
            np.add.at(bins[:, 0], idx, w); np.add.at(bins[:, 1], idx, c); np.add.at(bins[:, 2], idx, mu)
        if acc["w"] == 0:
            continue
        out[split] = {
            "policy_years": acc["w"], "claims": acc["claims"], "expected_claims": acc["exp"],
            "ae_frequency": acc["claims"] / acc["exp"],
            "poisson_deviance_per_1k_policy_years": 1000 * acc["dev"] / acc["w"],
            "gini_binned": _binned_gini(bins),
        }
    return out


def _binned_gini(bins: np.ndarray) -> float:
    """Exposure-weighted Gini of claims ordered by predicted rate (from PD bins)."""
    b = bins[bins[:, 0] > 0]
    if len(b) < 2 or b[:, 1].sum() == 0:
        return float("nan")
    b = b[::-1]  # bins are ascending in prediction; take riskiest first
    x = np.concatenate([[0], np.cumsum(b[:, 0]) / b[:, 0].sum()])
    y = np.concatenate([[0], np.cumsum(b[:, 1]) / b[:, 1].sum()])
    trap = getattr(np, "trapezoid", None) or np.trapz  # numpy<2 compat
    return float(2 * trap(y, x) - 1)


def lgd_metrics(con, model: lgd_model.LGDModel, batch_rows: int) -> dict:
    out = {}
    for split in ("train", "calib", "test"):
        s = dict(n=0, y=0.0, y2=0.0, p=0.0, se=0.0, ae=0.0)
        for _, _, df in iter_batches(con, "claims_lgd", model.features + LGD_EXTRA,
                                     f"split = '{split}'", "claim_id", batch_rows):
            p = model.predict(F.to_matrix(df, model.features))
            y = df["lgd"].to_numpy()
            s["n"] += len(y); s["y"] += y.sum(); s["y2"] += (y ** 2).sum(); s["p"] += p.sum()
            s["se"] += ((y - p) ** 2).sum(); s["ae"] += np.abs(y - p).sum()
        if s["n"] == 0:
            continue
        var = s["y2"] / s["n"] - (s["y"] / s["n"]) ** 2
        out[split] = {"claims": s["n"], "mean_actual_lgd": s["y"] / s["n"],
                      "mean_predicted_lgd": s["p"] / s["n"], "rmse": (s["se"] / s["n"]) ** 0.5,
                      "mae": s["ae"] / s["n"], "r2": 1 - (s["se"] / s["n"]) / var if var > 0 else float("nan")}
    return out


def train_pd(con, cfg, args, names: list[str]) -> dict:
    names = available_features(con, "model_cells", names)
    br = args.batch_rows or cfg["batching"]["batch_rows"]
    forest = make_forest(cfg, "pd_model", args)

    def batches(seed):
        return iter_batches(con, "model_cells", names + PD_EXTRA, "split = 'train' AND exposure > 0",
                            "row_key", br, seed)

    log.info("PD: fitting on train years %s", cfg.years("train"))
    forest.fit(batches, names, pd_model.prepare(names))
    model = pd_model.PDModel(forest, cfg["pd_model"]["calib_bins"])
    info = {}
    if cfg["pd_model"]["calibrate"]:
        log.info("PD: isotonic calibration on calib years %s", cfg.years("calib"))
        model.calib_start()
        for _, _, df in iter_batches(con, "model_cells", names + PD_EXTRA,
                                     "split = 'calib' AND exposure > 0", "row_key", br):
            model.calib_update(df)
        info = model.calib_finish()
    joblib.dump(model, cfg.models_dir / "pd_model.joblib", compress=3)
    m = {"calibration": info, **pd_metrics(con, model, br)}
    log.info("PD metrics: %s", json.dumps(m, indent=1, default=float))
    return m


def train_lgd(con, cfg, args, names: list[str]) -> dict:
    names = available_features(con, "claims_lgd", names)
    br = args.batch_rows or cfg["batching"]["batch_rows"]
    forest = make_forest(cfg, "lgd_model", args)

    def batches(seed):
        return iter_batches(con, "claims_lgd", names + LGD_EXTRA, "split = 'train'", "claim_id", br, seed)

    log.info("LGD: fitting on train years %s", cfg.years("train"))
    forest.fit(batches, names, lgd_model.prepare(names))
    model = lgd_model.LGDModel(forest)
    joblib.dump(model, cfg.models_dir / "lgd_model.joblib", compress=3)
    m = lgd_metrics(con, model, br)
    log.info("LGD metrics: %s", json.dumps(m, indent=1, default=float))
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--model", choices=["pd", "lgd", "both"], default="both")
    ap.add_argument("--batch-rows", type=int)
    ap.add_argument("--trees-per-batch", type=int)
    ap.add_argument("--min-trees", type=int)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(a.config)
    con = connect(cfg.db_path, read_only=True)
    check_split_integrity(con, cfg)
    names = F.names_from_config(cfg)
    drift = feature_drift(con, names, cfg.years("train"))
    drift.to_csv(cfg.outputs_dir / "feature_drift.csv", index=False)

    path = cfg.models_dir / "metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    t0 = time.time()
    if a.model in ("pd", "both"):
        metrics["pd"] = train_pd(con, cfg, a, names)
    if a.model in ("lgd", "both"):
        metrics["lgd"] = train_lgd(con, cfg, a, names)
    metrics["features"] = names
    metrics["drift_flagged_features"] = drift.loc[drift["flag"], "feature"].tolist()
    metrics["splits"] = {s: cfg.years(s) for s in ("train", "calib", "test")}
    path.write_text(json.dumps(metrics, indent=2, default=float))
    log.info("done in %.0fs -> %s", time.time() - t0, path)


if __name__ == "__main__":
    main()

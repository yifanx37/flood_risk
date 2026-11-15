"""
Score every cell and every paid claim in batches; write predictions to DuckDB.

    python -m flood.modeling.score

Tables written:
  cell_scores(row_key, pd_raw, pd, lgd, expected_claims, expected_loss)
      expected_claims = pd * exposure
      expected_loss   = pd * lgd * ead_years      (EL = PD x LGD x EAD)
  claim_scores(claim_id, lgd_pred, expected_paid)
      expected_paid   = lgd_pred * ead          (for severity A/E)
"""
from __future__ import annotations

import argparse
import logging

import joblib
import numpy as np
import pandas as pd

from flood.modeling import features as F
from flood.config import load_config
from flood.data.db import connect, iter_batches

log = logging.getLogger("flood.modeling.score")


def load_models(cfg):
    pdm = joblib.load(cfg.models_dir / "pd_model.joblib")
    lgdm = joblib.load(cfg.models_dir / "lgd_model.joblib")
    return pdm, lgdm


def _insert(con, table: str, df: pd.DataFrame) -> None:
    con.register("tmp_scores", df)
    con.execute(f"INSERT INTO {table} SELECT * FROM tmp_scores")
    con.unregister("tmp_scores")


def score_cells(con, pdm, lgdm, batch_rows: int) -> None:
    con.execute("""CREATE OR REPLACE TABLE cell_scores (row_key VARCHAR, pd_raw DOUBLE, pd DOUBLE,
                   lgd DOUBLE, expected_claims DOUBLE, expected_loss DOUBLE)""")
    cols = sorted(set(pdm.features) | set(lgdm.features)) + ["row_key", "exposure", "ead_years"]
    for b, nb, df in iter_batches(con, "model_cells", cols, "exposure > 0", "row_key", batch_rows):
        pd_raw = pdm.predict_raw(F.to_matrix(df, pdm.features))
        p = pdm.predict(F.to_matrix(df, pdm.features))
        lgd = lgdm.predict(F.to_matrix(df, lgdm.features))
        out = pd.DataFrame({"row_key": df["row_key"], "pd_raw": pd_raw, "pd": p, "lgd": lgd,
                            "expected_claims": p * df["exposure"].to_numpy(),
                            "expected_loss": p * lgd * df["ead_years"].to_numpy()})
        _insert(con, "cell_scores", out)
        log.info("cells batch %d/%d: %s rows", b + 1, nb, f"{len(df):,}")


def score_claims(con, lgdm, batch_rows: int) -> None:
    con.execute("CREATE OR REPLACE TABLE claim_scores (claim_id BIGINT, lgd_pred DOUBLE, expected_paid DOUBLE)")
    cols = lgdm.features + ["claim_id", "ead"]
    for b, nb, df in iter_batches(con, "claims_lgd", cols, "true", "claim_id", batch_rows):
        p = lgdm.predict(F.to_matrix(df, lgdm.features))
        _insert(con, "claim_scores", pd.DataFrame({
            "claim_id": df["claim_id"].astype(np.int64), "lgd_pred": p,
            "expected_paid": p * df["ead"].to_numpy()}))
        log.info("claims batch %d/%d: %s rows", b + 1, nb, f"{len(df):,}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--batch-rows", type=int)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(a.config)
    br = a.batch_rows or cfg["batching"]["batch_rows"]
    pdm, lgdm = load_models(cfg)
    con = connect(cfg.db_path)
    score_cells(con, pdm, lgdm, br)
    score_claims(con, lgdm, br)
    con.close()


if __name__ == "__main__":
    main()

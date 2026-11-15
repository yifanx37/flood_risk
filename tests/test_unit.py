import re

import duckdb
import numpy as np
import pandas as pd
import pytest
import yaml

from flood.config import REPO_ROOT, load_config
from flood.data.db import iter_batches
from flood.data.download import CLAIM_FIELDS, POLICY_FIELDS
from flood.modeling import features as F

POST_LOSS = ["paid", "damage", "flood_event", "cause_of_damage", "water", "premium"]


# ---------------------------------------------------------------- look-ahead
def test_feature_list_passes_leakage_guard():
    names = F.feature_names("tract")
    assert len(names) == len(set(names))
    assert "tract_prior_rel" in names and "tract_prior_rate" not in names
    assert not set(F.feature_names("tract", use_history=False)) & set(F.HISTORY_FEATURES)
    assert "tract_prior_rel" not in F.feature_names("county")


def test_history_off_by_default():
    cfg = load_config(REPO_ROOT / "config.yaml")
    assert cfg["features"]["use_history"] is False
    assert not set(F.names_from_config(cfg)) & set(F.HISTORY_FEATURES)


def test_guard_rejects_outcome_columns():
    for bad in ["paid", "building_damage", "flood_event", "exposure", "claims", "year", "premium"]:
        with pytest.raises(ValueError):
            F.assert_no_leakage(["elev_diff", bad])


def test_row_feature_sql_never_touches_post_loss_columns():
    for name, expr in F.ROW_FEATURES.items():
        for word in POST_LOSS:
            assert word not in expr.lower(), f"{name} uses {word}"


def test_downloader_never_requests_current_or_rr2_fields():
    for f in POLICY_FIELDS + CLAIM_FIELDS:
        assert "Current" not in f, f
        assert f != "fullRiskPremium"


def test_history_windows_exclude_current_year():
    sql = (REPO_ROOT / "sql" / "02_cells.sql").read_text()
    windows = re.findall(r"RANGE BETWEEN \{lookback\} PRECEDING AND (\d) PRECEDING", sql)
    assert windows and all(w == "1" for w in windows)
    assert "d.year BETWEEN h.year - {lookback} AND h.year - 1" in sql


def test_config_rejects_overlapping_splits(tmp_path):
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text())
    cfg["split"]["calib_years"] = [2019, 2021]
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        load_config(p)


# ---------------------------------------------------------------- batching
def test_batches_cover_every_row_exactly_once():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT range AS id, range % 7 AS g FROM range(25000)")
    seen = []
    nb_seen = set()
    for b, nb, df in iter_batches(con, "t", ["id", "g"], "true", "id", 4000, seed=3):
        seen.extend(df["id"].tolist())
        nb_seen.add(nb)
        assert df["g"].nunique() == 7          # random slices, not one group per batch
    assert nb_seen == {7}
    assert sorted(seen) == list(range(25000))


def test_batches_reshuffle_with_seed():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT range AS id FROM range(5000)")
    a = next(iter_batches(con, "t", ["id"], "true", "id", 1000, seed=1))[2]["id"]
    b = next(iter_batches(con, "t", ["id"], "true", "id", 1000, seed=2))[2]["id"]
    assert set(a) != set(b)


# ---------------------------------------------------------------- matrix
def test_to_matrix_fills_missing_with_sentinel():
    df = pd.DataFrame({"a": [1.0, None], "b": [None, 2]})
    X = F.to_matrix(df, ["a", "b"])
    assert X.dtype == np.float32 and X[1, 0] == F.MISSING and X[0, 1] == F.MISSING

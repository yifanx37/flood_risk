"""
Feature definitions: single source of truth for both models.

Every feature is a SQL expression over a row of stg_policies (one policy-year) or
stg_claims (one claim). Both views expose the same column names, and `year` is
the exposure year for policies and the loss year for claims. So the PD model
(cells = exposure-weighted averages of policy-year rows) and the LGD model
(claim rows) see identically defined features.

Look-ahead rules enforced here (see tests/test_leakage.py):
  * only attributes known when the policy is rated (no current flood zone,
    no current community, no Risk Rating 2.0 full-risk premium);
  * nothing recorded after a loss (damage, water depth, cause, event names);
  * history features only use years strictly before `year`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ZONES = ["V", "AE", "A_other", "AH_AO", "X", "D_unknown"]
OCCUPANCIES = ["single_family", "two_to_four", "other_residential", "non_residential", "unknown"]

# name -> SQL expression evaluated per policy-year / per claim
ROW_FEATURES: dict[str, str] = {
    "elev_diff": "elev_diff",
    "elev_diff_missing": "CASE WHEN elev_diff IS NULL THEN 1 ELSE 0 END",
    "building_age": "CASE WHEN year - construction_year >= 0 THEN year - construction_year END",
    "tenure": "CASE WHEN year - first_policy_year >= 0 THEN year - first_policy_year END",
    "log_ead": "ln(1 + ead)",
    "bldg_share": "cov_bldg / nullif(ead, 0)",
    "cov_to_rcv": "least(cov_bldg / rcv, 3)",
    "floors": "floors",
    "elevated": "elevated",
    "primary_res": "primary_res",
    "post_firm": "post_firm",
    "crs_class": "crs_class",
    "has_basement": "has_basement",
    "has_crawlspace": "has_crawlspace",
    "rental": "rental",
    "floodproofed": "floodproofed",
    "condo_assoc": "condo_assoc",
    "lat": "lat",
    "lon": "lon",
    **{f"zone_{z}": f"CASE WHEN zone_group = '{z}' THEN 1 ELSE 0 END" for z in ZONES},
    **{f"occ_{o}": f"CASE WHEN occupancy_group = '{o}' THEN 1 ELSE 0 END" for o in OCCUPANCIES},
}

# Built in SQL from prior years only (02_cells.sql).
# All are RELATIVE to the portfolio over the same window, so they rank places
# without carrying the (catastrophe-driven) level of recent years forward.
HISTORY_FEATURES = [
    "tract_prior_rel",       # smoothed tract claim rate / portfolio rate, years [y-L, y-1]
    "tract_prior_logexp",    # log AVERAGE ANNUAL policy-years behind the tract rate
    "county_prior_rel",      # smoothed county claim rate / portfolio rate, years [y-L, y-1]
    "county_decl_rel",       # county flood-type declarations / average county, years [y-L, y-1]
]

# Anything matching these must never be a model input.
BANNED_SUBSTRINGS = [
    "paid", "damage", "cause", "event", "water_depth", "current", "premium",
    "claims", "exposure", "lgd", "rate_actual", "split", "loss",
]
BANNED_EXACT = {"year", "state", "geo", "tract", "county", "row_key", "claim_id", "ead", "ead_years"}

MISSING = -999.0


def feature_names(cell_geo: str = "tract", use_history: bool = True) -> list[str]:
    hist = HISTORY_FEATURES if cell_geo == "tract" else [h for h in HISTORY_FEATURES
                                                         if not h.startswith("tract_")]
    if not use_history:
        hist = []
    names = list(ROW_FEATURES) + hist
    assert_no_leakage(names)
    return names


def names_from_config(cfg) -> list[str]:
    f = cfg["features"]
    return feature_names(f["cell_geo"], f.get("use_history", True))


def assert_no_leakage(names: list[str]) -> None:
    bad = [n for n in names
           if n in BANNED_EXACT or (any(b in n for b in BANNED_SUBSTRINGS)
                                    and n not in HISTORY_FEATURES)]
    if bad:
        raise ValueError(f"leaky or non-feature columns requested as features: {bad}")


def row_feature_select() -> str:
    """`expr AS name` list for a SELECT over stg_policies-year or stg_claims."""
    return ",\n        ".join(f"{expr} AS {name}" for name, expr in ROW_FEATURES.items())


def cell_feature_aggs(weight: str = "frac") -> str:
    """Exposure-weighted mean of each row feature, ignoring NULLs."""
    out = []
    for name in ROW_FEATURES:
        out.append(
            f"sum({weight} * {name}) FILTER (WHERE {name} IS NOT NULL)"
            f" / nullif(sum({weight}) FILTER (WHERE {name} IS NOT NULL), 0) AS {name}"
        )
    return ",\n        ".join(out)


def to_matrix(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    """Feature frame -> float32 matrix. Missing becomes a sentinel trees can split on."""
    missing = [n for n in names if n not in df.columns]
    if missing:
        raise KeyError(f"feature columns missing from batch: {missing}")
    return df[names].astype("float64").fillna(MISSING).to_numpy(dtype=np.float32)

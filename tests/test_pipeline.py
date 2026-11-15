"""End-to-end on synthetic data: ingest -> train -> score -> explain -> ae -> deck."""
import json
import subprocess
import sys

import duckdb
import pandas as pd
import pytest

from flood.config import REPO_ROOT


def run(module: str, root, *args):
    env = {"PYTHONPATH": str(REPO_ROOT / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin",
           "MPLBACKEND": "Agg"}
    r = subprocess.run([sys.executable, "-m", f"flood.{module}", "--config", str(root / "config.yaml"), *args],
                       capture_output=True, text=True, env=env, cwd=root)
    assert r.returncode == 0, f"{module} failed:\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}"
    return r


@pytest.fixture(scope="module")
def built(synthetic_project):
    root = synthetic_project
    run("pipeline", root)
    return root


@pytest.mark.parametrize(
    "module",
    (
        "data.download",
        "data.ingest",
        "modeling.diagnostics",
        "modeling.train",
        "modeling.score",
        "modeling.explain",
        "reporting.ae",
        "reporting.deck",
    ),
)
def test_module_entrypoints(module):
    run(module, REPO_ROOT, "--help")


def test_exposure_is_split_by_days_in_force(built):
    con = duckdb.connect(str(built / "flood.duckdb"), read_only=True)
    # each policy's yearly pieces sum to its days in force / 365.25
    # (policies running past the last model year are deliberately truncated)
    bad, n = con.execute("""
        SELECT count(*) FILTER (WHERE abs(f - want) > 1e-9), count(*) FROM (
            SELECT policy_id, sum(frac) AS f, any_value(date_diff('day', eff_date, end_date)) / 365.25 AS want
            FROM policy_years WHERE end_date <= DATE '2026-01-01' GROUP BY policy_id)""").fetchone()
    assert n > 10_000 and bad == 0
    # a policy spanning two years contributes to both
    assert con.execute("SELECT count(*) FROM (SELECT policy_id FROM policy_years "
                       "GROUP BY 1 HAVING count(*) = 2)").fetchone()[0] > 0


def test_history_uses_only_prior_years(built):
    con = duckdb.connect(str(built / "flood.duckdb"), read_only=True)
    t = con.execute("SELECT tract, county, year, exposure, claims FROM tract_year").df()
    h = con.execute("SELECT tract, year, tract_prior_rate, tract_prior_rel FROM tract_history").df()
    c = con.execute("SELECT county, year, county_prior_rate, global_prior_rate FROM county_history").df()
    row = h.dropna().sample(1, random_state=0).iloc[0]
    tr, y = row["tract"], row["year"]
    county = t.loc[t.tract == tr, "county"].iloc[0]
    prior = t[(t.tract == tr) & (t.year < y) & (t.year >= y - 10)]
    cy = c.loc[(c.county == county) & (c.year == y)].iloc[0]
    crate = 0 if pd.isna(cy["county_prior_rate"]) else cy["county_prior_rate"]
    want = (prior.claims.sum() + 20 * crate) / (prior.exposure.sum() + 20)
    assert abs(row["tract_prior_rate"] - want) < 1e-9
    assert abs(row["tract_prior_rel"] - want / cy["global_prior_rate"]) < 1e-9
    # portfolio rate also uses only earlier years
    g = t[(t.year < y) & (t.year >= y - 10)]
    assert abs(cy["global_prior_rate"] - g.claims.sum() / g.exposure.sum()) < 1e-9


def test_claims_reconcile_between_tables(built):
    con = duckdb.connect(str(built / "flood.duckdb"), read_only=True)
    a = con.execute("SELECT sum(claims), sum(paid) FROM model_cells").fetchone()
    b = con.execute("SELECT count(*), sum(paid) FROM claims_lgd").fetchone()
    # claims_lgd also requires ead > 0, so it can be <= model_cells
    assert b[0] <= a[0] and a[0] - b[0] <= 0.01 * a[0]


def test_predictions_in_range_and_train_ae_near_one(built):
    con = duckdb.connect(str(built / "flood.duckdb"), read_only=True)
    lo, hi = con.execute("SELECT min(pd), max(pd) FROM cell_scores").fetchone()
    assert 0 <= lo and hi <= 1
    lo, hi = con.execute("SELECT min(lgd_pred), max(lgd_pred) FROM claim_scores").fetchone()
    assert 0 <= lo and hi <= 1
    m = json.loads((built / "models" / "metrics.json").read_text())
    assert 0.8 < m["pd"]["train"]["ae_frequency"] < 1.25
    assert m["pd"]["test"]["gini_binned"] > 0.1          # planted signal is found out of time
    assert abs(m["lgd"]["train"]["mean_actual_lgd"] - m["lgd"]["train"]["mean_predicted_lgd"]) < 0.02


def test_no_time_leak_out_of_time_level(built):
    """A long-run model should predict the TRAIN-period average rate in later years,
    so out-of-time A/E should track (later actual rate / train actual rate).
    History features that trend with time (the bug this guards against) inflate
    later-year predictions and break this."""
    m = json.loads((built / "models" / "metrics.json").read_text())["pd"]
    train_rate = m["train"]["claims"] / m["train"]["policy_years"]
    for split in ("calib", "test"):
        ideal = (m[split]["claims"] / m[split]["policy_years"]) / train_rate
        assert abs(m[split]["ae_frequency"] / ideal - 1) < 0.2, (split, m[split]["ae_frequency"], ideal)


def test_outputs_exist(built):
    out = built / "outputs"
    assert (out / "flood_ae_deck.pptx").stat().st_size > 50_000
    assert (out / "shap" / "pd_beeswarm.png").exists()
    ae = pd.read_csv(out / "ae" / "ae_zone_group.csv")
    tot = ae[ae.level == "TOTAL"].iloc[0]
    assert tot["actual_loss"] > 0 and tot["expected_loss"] > 0

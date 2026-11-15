"""
Actual vs expected by cut, computed in DuckDB from the scored tables.

    python -m flood.reporting.ae                  # split from config (default: test)
    python -m flood.reporting.ae --split train

For each cut, three A/E ratios:
  frequency  = actual paid claims  / sum(PD x policy-years)
  severity   = actual paid amount  / sum(predicted LGD x EAD) over the actual claims
  loss       = actual paid amount  / sum(PD x LGD x EAD-years)     (the headline A/E)
Frequency gets a Poisson 95% interval. Loss A/E has no simple interval: flood
claims arrive in correlated catastrophe clusters, so read it with the by-year cut.

Writes outputs/ae/ae_<cut>.csv and outputs/ae/ae_all.parquet.
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from flood.config import load_config
from flood.data.db import connect

log = logging.getLogger("flood.reporting.ae")

CLAIM_LEVEL_CUTS = {"state", "zone_group", "occupancy_group", "construction_era", "coverage_band",
                    "elev_diff_band", "year"}


def scored_cells_view(con) -> None:
    con.execute("""
        CREATE OR REPLACE TEMP VIEW scored AS
        WITH s AS (
            SELECT m.*, coalesce(c.pd, 0) AS pd, coalesce(c.lgd, 0) AS lgd_pred,
                   coalesce(c.expected_claims, 0) AS expected_claims,
                   coalesce(c.expected_loss, 0) AS expected_loss
            FROM model_cells m LEFT JOIN cell_scores c USING (row_key)
        )
        SELECT *,
            -- exposure-weighted PD decile within each split (1 = lowest risk)
            CASE WHEN exposure > 0 THEN least(10, 1 + CAST(floor(10 *
                (sum(exposure) OVER (PARTITION BY split ORDER BY pd, row_key
                                     ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) - exposure)
                / sum(exposure) OVER (PARTITION BY split)) AS INT))
            END AS pd_decile
        FROM s""")


def ae_for_cut(con, cut: str, split: str) -> pd.DataFrame:
    cells = con.execute(f"""
        SELECT coalesce(CAST({cut} AS VARCHAR), 'no exposure') AS level,
            sum(exposure)        AS policy_years,
            sum(ead_years)       AS ead_years,
            sum(claims)          AS actual_claims,
            sum(expected_claims) AS expected_claims,
            sum(paid)            AS actual_loss,
            sum(expected_loss)   AS expected_loss
        FROM scored WHERE split = '{split}' GROUP BY 1""").df()
    if cut in CLAIM_LEVEL_CUTS:
        sev = con.execute(f"""
            SELECT coalesce(CAST(l.{cut} AS VARCHAR), 'no exposure') AS level, sum(l.paid) AS sev_actual,
                   sum(s.expected_paid) AS sev_expected
            FROM claims_lgd l JOIN claim_scores s USING (claim_id)
            WHERE l.split = '{split}' GROUP BY 1""").df()
        cells = cells.merge(sev, on="level", how="left")
    else:
        cells["sev_actual"] = float("nan"); cells["sev_expected"] = float("nan")
    tot = cells.drop(columns="level").sum(numeric_only=True)
    tot["level"] = "TOTAL"
    df = pd.concat([cells, tot.to_frame().T], ignore_index=True)
    num = [c for c in df.columns if c != "level"]
    df[num] = df[num].astype(float)
    df["ae_frequency"] = df["actual_claims"] / df["expected_claims"]
    df["ae_frequency_lo95"] = (df["actual_claims"] - 1.96 * df["actual_claims"] ** 0.5).clip(lower=0) / df["expected_claims"]
    df["ae_frequency_hi95"] = (df["actual_claims"] + 1.96 * df["actual_claims"] ** 0.5) / df["expected_claims"]
    df["ae_severity"] = df["sev_actual"] / df["sev_expected"]
    df["ae_loss"] = df["actual_loss"] / df["expected_loss"]
    df["share_of_exposure"] = df["policy_years"] / tot["policy_years"]
    df.insert(0, "cut", cut)
    df.insert(1, "split", split)
    order = df["level"].eq("TOTAL")
    return pd.concat([df[~order].sort_values("level"), df[order]], ignore_index=True)


def run(cfg, split: str | None = None) -> pd.DataFrame:
    split = split or cfg["ae"]["split"]
    out = cfg.outputs_dir / "ae"
    out.mkdir(parents=True, exist_ok=True)
    con = connect(cfg.db_path, read_only=True)
    scored_cells_view(con)
    frames = []
    for cut in cfg["ae"]["cuts"]:
        df = ae_for_cut(con, cut, split)
        df.to_csv(out / f"ae_{cut}.csv", index=False)
        frames.append(df)
        tot = df[df["level"] == "TOTAL"].iloc[0]
        log.info("%-18s levels=%-3d A/E loss=%.3f freq=%.3f", cut, len(df) - 1, tot["ae_loss"],
                 tot["ae_frequency"])
    # Overall A/E by split for the deck's summary slide.
    summary = pd.concat([ae_for_cut(con, "'all'", s).assign(cut="overall") for s in ("train", "calib", "test")])
    summary = summary[summary["level"] == "TOTAL"]
    summary.to_csv(out / "ae_by_split.csv", index=False)
    allf = pd.concat(frames, ignore_index=True)
    allf.to_parquet(out / "ae_all.parquet", index=False)
    con.close()
    return allf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--split", choices=["train", "calib", "test"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(load_config(a.config), a.split)


if __name__ == "__main__":
    main()

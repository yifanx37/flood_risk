"""
Build data/flood.duckdb from data/raw.

    python -m flood.data.ingest
    python -m flood.data.ingest --memory-limit 6GB

Creates: staging views (stg_policies, stg_claims, stg_declarations, policy_years),
tables tract_year, county_history, tract_history, model_cells (PD), claims_lgd
(LGD) and fs_* tables with the FloodSmart workbooks as-is.
"""
from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path

import pandas as pd

from flood.modeling import features
from flood.config import REPO_ROOT, load_config
from flood.data.db import connect

log = logging.getLogger("flood.data.ingest")
SQL_DIR = REPO_ROOT / "sql"


def render(sql: str, params: dict) -> str:
    out = sql
    for k, v in params.items():
        out = out.replace("{" + k + "}", str(v))
    left = re.findall(r"\{[a-z_]+\}", out)
    if left:
        raise ValueError(f"unfilled SQL placeholders: {sorted(set(left))}")
    return out


def sql_params(cfg) -> dict:
    tr, ca, te = cfg.years("train"), cfg.years("calib"), cfg.years("test")
    geo = cfg["features"]["cell_geo"]
    if geo not in ("tract", "county"):
        raise ValueError("features.cell_geo must be 'tract' or 'county'")
    split_case = (f"CASE WHEN k.year BETWEEN {tr[0]} AND {tr[1]} THEN 'train' "
                  f"WHEN k.year BETWEEN {ca[0]} AND {ca[1]} THEN 'calib' "
                  f"WHEN k.year BETWEEN {te[0]} AND {te[1]} THEN 'test' ELSE 'other' END")
    return {
        "raw": cfg.raw_dir.as_posix(),
        "geo_expr": geo,
        "lookback": cfg["features"]["history_lookback_years"],
        "history_start": cfg["features"].get("history_start_year", 2010),
        "year_lo": tr[0], "year_hi": te[1],
        "train_lo": tr[0], "train_hi": tr[1], "calib_lo": ca[0], "calib_hi": ca[1],
        "test_lo": te[0], "test_hi": te[1],
        "split_case": split_case,
        "row_features": features.row_feature_select(),
        "cell_feature_aggs": features.cell_feature_aggs(),
        "tract_cols": ", th.tract_prior_rate, th.tract_prior_rel, th.tract_prior_logexp" if geo == "tract" else "",
        "tract_join": ("LEFT JOIN tract_history th ON th.tract = k.geo AND th.year = k.year"
                       if geo == "tract" else ""),
    }


def run_sql_file(con, path: Path, params: dict) -> None:
    # Drop line comments first (they mention placeholders), then fill
    # placeholders and split on statement boundaries. Our SQL has no
    # semicolons or '--' inside string literals.
    sql = "\n".join(ln.split("--", 1)[0] for ln in path.read_text().splitlines())
    sql = render(sql, params)
    stmts = [s.strip() for s in sql.split(";") if s.strip() and not _only_comments(s)]
    for s in stmts:
        head = re.search(r"CREATE OR REPLACE (\w+) (\w+)", s)
        t0 = time.time()
        con.execute(s)
        if head:
            log.info("  %-6s %-22s %.1fs", head.group(1).lower(), head.group(2), time.time() - t0)


def _only_comments(s: str) -> bool:
    return all(not ln.strip() or ln.strip().startswith("--") for ln in s.splitlines())


def load_floodsmart(con, folder: Path) -> None:
    """Store every sheet of every FloodSmart workbook as fs_<file>_<sheet>, untouched."""
    for f in sorted(folder.glob("*.xlsx")):
        try:
            sheets = pd.read_excel(f, sheet_name=None, header=None, dtype=str)
        except Exception as e:
            log.warning("skip %s: %s", f.name, e)
            continue
        base = re.sub(r"\W+", "_", f.stem.replace("nfip_", "")).strip("_")[:40]
        for sheet, df in sheets.items():
            sheet_slug = re.sub(r"\W+", "_", str(sheet)).strip("_")[:20]
            name = f"fs_{base}_{sheet_slug}".lower()
            con.register("tmp_fs", df.rename(columns=lambda c: f"c{c}"))
            con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM tmp_fs')
            con.unregister("tmp_fs")
        log.info("floodsmart: %s (%d sheets)", f.name, len(sheets))


def summarize(con) -> None:
    for q, label in [
        ("SELECT count(*) FROM model_cells", "model_cells rows"),
        ("SELECT split, round(sum(exposure)) AS policy_years, sum(claims) AS claims, "
         "round(sum(paid)/1e6,1) AS paid_m FROM model_cells GROUP BY split ORDER BY split", "by split"),
        ("SELECT round(100 * sum(paid) FILTER (WHERE exposure = 0) / nullif(sum(paid),0), 2) "
         "FROM model_cells", "% of paid loss in cells with no exposure (unmatched claims)"),
        ("SELECT split, count(*), round(avg(lgd),3) FROM claims_lgd GROUP BY split ORDER BY split",
         "claims_lgd by split"),
    ]:
        log.info("%s:\n%s", label, con.execute(q).df().to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--memory-limit", help="e.g. 6GB; DuckDB spills to disk beyond this")
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(a.config)
    con = connect(cfg.db_path, memory_limit=a.memory_limit, threads=a.threads)
    params = sql_params(cfg)
    for f in sorted(SQL_DIR.glob("*.sql")):
        log.info("running %s", f.name)
        run_sql_file(con, f, params)
    fs = cfg.raw_dir / "floodsmart"
    if fs.exists():
        load_floodsmart(con, fs)
    summarize(con)
    con.close()


if __name__ == "__main__":
    main()

"""
Feature drift check: does any feature act as a hidden calendar-year counter?

Flood frequency is dominated by catastrophe years. If a feature trends with
calendar time, the forest can use it to memorise which training years were
catastrophe years and project that level forward. This module computes each
feature's exposure-weighted mean by year in DuckDB and flags features whose
yearly mean is strongly rank-correlated with the year inside the training
window.

    python -m flood.modeling.diagnostics            # writes outputs/feature_drift.csv
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from flood.modeling import features as F
from flood.config import load_config
from flood.data.db import connect

log = logging.getLogger("flood.modeling.diagnostics")


def feature_drift(con, names: list[str], train_years: tuple[int, int], threshold: float = 0.8,
                  min_shift: float = 0.25) -> pd.DataFrame:
    """Flag a feature when either
      * it trends inside the training years: |Spearman(yearly mean, year)| >=
        threshold AND first-to-last shift >= min_shift SDs; or
      * its mean after the training window differs from the training mean by
        >= min_shift SDs (distribution shift the forest never saw)."""
    lo, hi = train_years
    sd = con.execute("SELECT " + ", ".join(
        f"sqrt(greatest(sum(exposure * {n}^2) FILTER (WHERE {n} IS NOT NULL) / "
        f"nullif(sum(exposure) FILTER (WHERE {n} IS NOT NULL), 0) - (sum(exposure * {n}) FILTER "
        f"(WHERE {n} IS NOT NULL) / nullif(sum(exposure) FILTER (WHERE {n} IS NOT NULL), 0))^2, 0)) AS {n}"
        for n in names) + f" FROM model_cells WHERE exposure > 0 AND year BETWEEN {lo} AND {hi}").df().iloc[0]
    aggs = ", ".join(f"sum(exposure * {n}) FILTER (WHERE {n} IS NOT NULL) / "
                     f"nullif(sum(exposure) FILTER (WHERE {n} IS NOT NULL), 0) AS {n}" for n in names)
    by_year = con.execute(f"SELECT year, {aggs} FROM model_cells WHERE exposure > 0 "
                          f"GROUP BY year ORDER BY year").df().set_index("year")
    tr = by_year.loc[train_years[0]:train_years[1]]
    later = by_year.loc[train_years[1] + 1:]
    rows = []
    for n in names:
        s = tr[n].dropna()
        rho = (float(s.rank().corr(pd.Series(s.index, index=s.index).rank()))
               if len(s) > 2 else np.nan)
        first = s.iloc[0] if len(s) else np.nan
        last = s.iloc[-1] if len(s) else np.nan
        sdn = sd[n] if sd[n] and np.isfinite(sd[n]) else np.nan
        shift = abs(last - first) / sdn
        # Out-of-time shift: later years vs the training average, in training SDs.
        oot = abs(later[n].mean() - s.mean()) / sdn if len(later) else np.nan
        trend_flag = (len(s) <= 2 and np.isfinite(shift) and shift >= min_shift) or \
                     (np.isfinite(rho) and abs(rho) >= threshold and np.isfinite(shift) and shift >= min_shift)
        oot_flag = bool(np.isfinite(oot) and oot >= min_shift)
        rows.append({"feature": n, "spearman_vs_year_train": rho, "train_first": first,
                     "train_last": last, "shift_in_sd": shift, "post_train_shift_in_sd": oot,
                     "flag": bool(trend_flag or oot_flag),
                     "reason": ", ".join(r for r, f in (("trends in train", trend_flag),
                                                         ("shifts after train", oot_flag)) if f)})
    out = pd.DataFrame(rows).sort_values("post_train_shift_in_sd", ascending=False, na_position="last")
    if len(tr) <= 2:
        log.warning("only %d training years: within-train trend test is weak", len(tr))
    for r in out[out["flag"]].itertuples():
        log.warning("feature %-20s %s (train trend rho=%+.2f, shift %.2f sd; after train %.2f sd). "
                    "It can carry calendar-time / catastrophe level into later years: compare a run "
                    "without it.", r.feature, r.reason, r.spearman_vs_year_train, r.shift_in_sd,
                    r.post_train_shift_in_sd)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--threshold", type=float, default=0.8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(a.config)
    con = connect(cfg.db_path, read_only=True)
    df = feature_drift(con, F.names_from_config(cfg), cfg.years("train"), a.threshold)
    path = cfg.outputs_dir / "feature_drift.csv"
    df.to_csv(path, index=False)
    log.info("feature drift:\n%s\n-> %s", df.head(12).to_string(index=False), path)


if __name__ == "__main__":
    main()

"""
SHAP interpretation of the PD and LGD forests.

    python -m flood.modeling.explain
    python -m flood.modeling.explain --sample-rows 2000

Uses TreeExplainer on a reservoir sample of training rows drawn from DuckDB
(exposure-weighted for PD so the plots reflect where the policies are).
SHAP explains the raw forest output. For PD that is the uncalibrated rate;
isotonic calibration is monotone, so the ranking and direction of effects carry
over.

Writes outputs/shap/{pd,lgd}_{beeswarm,importance,dependence_<feature>}.png and
{pd,lgd}_importance.csv.
"""
from __future__ import annotations

import argparse
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from flood.modeling import features as F  # noqa: E402
from flood.config import load_config  # noqa: E402
from flood.data.db import connect  # noqa: E402

log = logging.getLogger("flood.modeling.explain")


def _sample(con, table: str, cols: list[str], where: str, n: int, seed: int, weight: str | None):
    cols_sql = ", ".join(dict.fromkeys(cols))
    if weight:
        # Weighted sampling without replacement (Efraimidis-Spirakis keys).
        q = (f"SELECT {cols_sql} FROM {table} WHERE {where} AND {weight} > 0 "
             f"ORDER BY -ln(random()) / {weight} LIMIT {int(n)}")
        con.execute(f"SELECT setseed({(seed % 1000) / 1000})")
        return con.execute(q).df()
    return con.execute(f"SELECT {cols_sql} FROM {table} WHERE {where} USING SAMPLE "
                       f"reservoir({int(n)} ROWS) REPEATABLE ({seed})").df()


def explain(model, df: pd.DataFrame, name: str, out_dir, top_k: int = 4) -> pd.DataFrame:
    names = model.features
    X = pd.DataFrame(F.to_matrix(df, names), columns=names)
    explainer = shap.TreeExplainer(model.forest.model)
    sv = explainer.shap_values(X, check_additivity=False)
    exp = shap.Explanation(values=sv, base_values=np.full(len(X), explainer.expected_value).ravel(),
                           data=X.replace(F.MISSING, np.nan).to_numpy(), feature_names=names)

    imp = (pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)})
           .sort_values("mean_abs_shap", ascending=False))
    imp.to_csv(out_dir / f"{name}_importance.csv", index=False)

    plt.figure()
    shap.plots.beeswarm(exp, max_display=15, show=False)
    plt.title(f"{name.upper()}: SHAP values (training sample)")
    plt.tight_layout(); plt.savefig(out_dir / f"{name}_beeswarm.png", dpi=150); plt.close("all")

    plt.figure()
    shap.plots.bar(exp, max_display=15, show=False)
    plt.title(f"{name.upper()}: mean |SHAP|")
    plt.tight_layout(); plt.savefig(out_dir / f"{name}_importance.png", dpi=150); plt.close("all")

    for feat in imp["feature"].head(top_k):
        plt.figure()
        shap.plots.scatter(exp[:, feat], show=False)
        plt.title(f"{name.upper()}: {feat}")
        plt.tight_layout(); plt.savefig(out_dir / f"{name}_dependence_{feat}.png", dpi=150)
        plt.close("all")
    log.info("%s top features:\n%s", name, imp.head(10).to_string(index=False))
    return imp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--sample-rows", type=int)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(a.config)
    n = a.sample_rows or cfg["shap"]["sample_rows"]
    out = cfg.outputs_dir / "shap"
    out.mkdir(parents=True, exist_ok=True)
    con = connect(cfg.db_path, read_only=True)

    pdm = joblib.load(cfg.models_dir / "pd_model.joblib")
    df = _sample(con, "model_cells", pdm.features, "split = 'train'", n, cfg["seed"], "exposure")
    explain(pdm, df, "pd", out)

    lgdm = joblib.load(cfg.models_dir / "lgd_model.joblib")
    df = _sample(con, "claims_lgd", lgdm.features, "split = 'train'", n, cfg["seed"], None)
    explain(lgdm, df, "lgd", out)


if __name__ == "__main__":
    main()

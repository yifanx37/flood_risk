"""
Build the A/E deck (PowerPoint) from outputs/ae, outputs/shap and models/metrics.json.

    python -m flood.reporting.deck                       # -> outputs/flood_ae_deck.pptx
    python -m flood.reporting.deck --max-levels 15

Run after: ingest -> train -> score -> explain -> ae.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

from flood.reporting import charts
from flood.config import load_config

log = logging.getLogger("flood.reporting.deck")

INK = RGBColor(0x0B, 0x0B, 0x0B)
INK_2 = RGBColor(0x52, 0x51, 0x4E)
RULE = RGBColor(0xE4, 0xE3, 0xDF)
ACCENT = RGBColor(0x2A, 0x78, 0xD6)
HEAD_FILL = RGBColor(0xF0, 0xEF, 0xEC)

CUT_LABELS = {
    "state": "State", "zone_group": "Rated flood zone", "occupancy_group": "Occupancy",
    "construction_era": "Construction era", "coverage_band": "Coverage (EAD) band",
    "elev_diff_band": "Elevation difference (lowest floor vs BFE)", "pd_decile": "PD decile",
    "year": "Calendar year",
}
SHORT_LABELS = {**CUT_LABELS, "elev_diff_band": "Elevation difference",
                "coverage_band": "Coverage band"}
SUM_COLS = ["policy_years", "ead_years", "actual_claims", "expected_claims", "actual_loss",
            "expected_loss", "sev_actual", "sev_expected"]


# --------------------------------------------------------------------------- helpers
def recompute_ratios(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ae_frequency"] = df["actual_claims"] / df["expected_claims"]
    sd = np.sqrt(df["actual_claims"])
    df["ae_frequency_lo95"] = (df["actual_claims"] - 1.96 * sd).clip(lower=0) / df["expected_claims"]
    df["ae_frequency_hi95"] = (df["actual_claims"] + 1.96 * sd) / df["expected_claims"]
    df["ae_severity"] = df["sev_actual"] / df["sev_expected"]
    df["ae_loss"] = df["actual_loss"] / df["expected_loss"]
    return df


def fold_small_levels(df: pd.DataFrame, max_levels: int) -> pd.DataFrame:
    """Keep the largest levels by exposure; fold the rest into 'Other (n)'."""
    body, total = df[df["level"] != "TOTAL"], df[df["level"] == "TOTAL"]
    if len(body) <= max_levels:
        return df
    body = body.sort_values("policy_years", ascending=False)
    keep, rest = body.head(max_levels - 1), body.iloc[max_levels - 1:]
    other = rest[SUM_COLS].sum(min_count=1).to_frame().T
    other["level"] = f"Other ({len(rest)})"
    other["cut"] = df["cut"].iloc[0]
    out = pd.concat([keep, other], ignore_index=True)
    out = recompute_ratios(out)
    return pd.concat([out, total], ignore_index=True)


def pretty_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the a_/b_ sort prefixes used to order bands in SQL."""
    return df.assign(level=df["level"].astype(str).str.replace(r"^[a-e]_", "", regex=True)
                     .str.replace("_", " "))


def ordered(df: pd.DataFrame, cut: str) -> pd.DataFrame:
    body, total = df[df["level"] != "TOTAL"], df[df["level"] == "TOTAL"]
    if cut in ("pd_decile", "year"):
        body = body.assign(_k=pd.to_numeric(body["level"], errors="coerce")).sort_values("_k").drop(columns="_k")
    elif cut == "state":
        body = body.sort_values("policy_years", ascending=False)
    return pd.concat([body, total], ignore_index=True)


def fmt_money(x: float) -> str:
    if not np.isfinite(x):
        return "–"
    return f"${x / 1e9:,.2f}bn" if abs(x) >= 1e9 else f"${x / 1e6:,.1f}m"


def fmt_ratio(x: float) -> str:
    return "–" if not np.isfinite(x) else f"{x:.2f}"


def headline(df: pd.DataFrame, cut: str) -> str:
    body = df[(df["level"] != "TOTAL") & np.isfinite(df["ae_loss"]) & (df["expected_loss"] > 0)]
    tot = df[df["level"] == "TOTAL"].iloc[0]
    label = SHORT_LABELS.get(cut, cut)
    if body.empty:
        return f"{label}: total loss A/E {fmt_ratio(tot['ae_loss'])}"
    hi, lo = body.loc[body["ae_loss"].idxmax()], body.loc[body["ae_loss"].idxmin()]
    return (f"{label}: loss A/E runs from {lo['ae_loss']:.2f} ({lo['level']}) "
            f"to {hi['ae_loss']:.2f} ({hi['level']}); total {tot['ae_loss']:.2f}")


# --------------------------------------------------------------------------- slide primitives
class Deck:
    W, H = Inches(13.333), Inches(7.5)
    M = Inches(0.5)

    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = self.W, self.H
        self.blank = self.prs.slide_layouts[6]

    def slide(self, title: str, kicker: str = ""):
        s = self.prs.slides.add_slide(self.blank)
        if kicker:
            self.text(s, kicker.upper(), self.M, Inches(0.3), self.W - 2 * self.M, Inches(0.3),
                      size=10, color=ACCENT, bold=True)
        self.text(s, title, self.M, Inches(0.55), self.W - 2 * self.M, Inches(0.8), size=22, bold=True)
        line = s.shapes.add_connector(1, self.M, Inches(1.35), self.W - self.M, Inches(1.35))
        line.line.color.rgb = RULE
        return s

    def text(self, s, txt, x, y, w, h, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT):
        tb = s.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        for i, para in enumerate(txt if isinstance(txt, list) else [txt]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = para
            r.font.size, r.font.bold, r.font.color.rgb = Pt(size), bold, color
        return tb

    def bullets(self, s, items, x, y, w, h, size=15):
        tb = s.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        for i, it in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            sub = it.startswith("  ")
            r = p.add_run()
            r.text = ("– " if sub else "• ") + it.strip()
            r.font.size = Pt(size - 2 if sub else size)
            r.font.color.rgb = INK_2 if sub else INK
            p.level = 1 if sub else 0
            p.space_after = Pt(6)
        return tb

    def table(self, s, df: pd.DataFrame, x, y, w, row_h=Inches(0.27), size=9, bold_last=False):
        rows, cols = df.shape[0] + 1, df.shape[1]
        shp = s.shapes.add_table(rows, cols, x, y, w, Emu(int(row_h * rows)))
        t = shp.table
        for j, c in enumerate(df.columns):
            cell = t.cell(0, j)
            cell.text = str(c)
            cell.fill.solid(); cell.fill.fore_color.rgb = HEAD_FILL
        for i, (_, r) in enumerate(df.iterrows(), start=1):
            for j, v in enumerate(r):
                t.cell(i, j).text = str(v)
                t.cell(i, j).fill.background()
        for i in range(rows):
            t.rows[i].height = row_h
            for j in range(cols):
                for p in t.cell(i, j).text_frame.paragraphs:
                    p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
                    for r in p.runs:
                        r.font.size = Pt(size)
                        r.font.color.rgb = INK
                        r.font.bold = (i == 0) or (bold_last and i == rows - 1)
                t.cell(i, j).margin_left = t.cell(i, j).margin_right = Inches(0.05)
                t.cell(i, j).margin_top = t.cell(i, j).margin_bottom = Inches(0.01)
        return shp

    def image(self, s, path: Path, x, y, max_w, max_h):
        from PIL import Image
        with Image.open(path) as im:
            ratio = im.width / im.height
        w, h = max_w, int(max_w / ratio)
        if h > max_h:
            h, w = max_h, int(max_h * ratio)
        return s.shapes.add_picture(str(path), x, y, w, h)

    def notes(self, s, txt: str):
        s.notes_slide.notes_text_frame.text = txt

    def save(self, path: Path):
        self.prs.save(str(path))


# --------------------------------------------------------------------------- build
def ae_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Level": df["level"].astype(str),
        "Exposure %": (100 * df["policy_years"] / df.loc[df["level"] == "TOTAL", "policy_years"].iloc[0]).map(lambda v: f"{v:.1f}"),
        "Claims": df["actual_claims"].map(lambda v: f"{v:,.0f}"),
        "Freq A/E": df["ae_frequency"].map(fmt_ratio),
        "Sev A/E": df["ae_severity"].map(fmt_ratio),
        "Actual loss": df["actual_loss"].map(fmt_money),
        "Expected loss": df["expected_loss"].map(fmt_money),
        "Loss A/E": df["ae_loss"].map(fmt_ratio),
    })


def build(cfg, max_levels: int = 18) -> Path:
    out_dir = cfg.outputs_dir
    ae_dir, shap_dir = out_dir / "ae", out_dir / "shap"
    chart_dir = out_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((cfg.models_dir / "metrics.json").read_text())
    split = cfg["ae"]["split"]
    by_split = pd.read_csv(ae_dir / "ae_by_split.csv")
    d = Deck()

    # 1. Title
    s = d.prs.slides.add_slide(d.blank)
    d.text(s, "NFIP flood loss model", d.M, Inches(2.4), Inches(12), Inches(1), size=36, bold=True)
    d.text(s, "Expected loss = PD × LGD × EAD, with actual-vs-expected by segment",
           d.M, Inches(3.3), Inches(12), Inches(0.6), size=18, color=INK_2)
    tr, ca, te = (metrics["splits"][k] for k in ("train", "calib", "test"))
    d.text(s, [f"Train {tr[0]}–{tr[1]} · Calibrate {ca[0]}–{ca[1]} · Test {te[0]}–{te[1]}  (out-of-time)",
               f"Source: OpenFEMA NFIP Redacted Policies & Claims (v3), FEMA disaster declarations · {date.today():%B %Y}"],
           d.M, Inches(4.3), Inches(12), Inches(1), size=13, color=INK_2)

    # 2. Data and design
    s = d.slide("Data: policy-years and paid claims by split", "Data")
    tbl = by_split.assign(Split=by_split["split"].str.title())
    tbl = pd.DataFrame({
        "Split": tbl["Split"], "Years": [f"{metrics['splits'][k][0]}–{metrics['splits'][k][1]}" for k in by_split["split"]],
        "Policy-years": tbl["policy_years"].map(lambda v: f"{v:,.0f}"),
        "Paid claims": tbl["actual_claims"].map(lambda v: f"{v:,.0f}"),
        "Claims / 100 PY": (100 * tbl["actual_claims"] / tbl["policy_years"]).map(lambda v: f"{v:.2f}"),
        "Paid loss": tbl["actual_loss"].map(fmt_money),
        "Loss A/E": tbl["ae_loss"].map(fmt_ratio)})
    d.table(s, tbl, d.M, Inches(1.7), Inches(12.3), row_h=Inches(0.4), size=12)
    d.bullets(s, [
        "Exposure: each policy term is split across calendar years by days in force (cancellations end exposure early).",
        "PD cells: state × census tract × zone × occupancy × construction era × coverage band × year; "
        "continuous features are exposure-weighted means inside each cell.",
        "LGD rows: individual paid claims. LGD = (building + contents paid) ÷ (building + contents coverage). ICC excluded.",
        "Public claims and policies share no policy ID, so PD is fitted as a claim rate per cell rather than per policy.",
    ], d.M, Inches(3.8), Inches(12.3), Inches(3.3), size=14)

    # 3. Method and look-ahead guards
    s = d.slide("Method: two batched random forests, no look-ahead", "Method")
    d.bullets(s, [
        "PD forest: target = claims ÷ policy-years, weighted by policy-years; leaves hold sum(claims)/sum(exposure).",
        "  Isotonic calibration on the calibration years only.",
        "LGD forest: paid claims only. EL = P(claim)·E[paid/EAD | claim]·EAD holds exactly, so no selection correction is needed.",
        "Batched training: rows are hashed into random batches pulled from DuckDB; each batch adds trees (warm start).",
        "Look-ahead guards:",
        "  Features are rating attributes known at inception; current flood zone, RR2.0 full-risk premium, damage, water depth, cause and event fields are banned.",
        "  History features (tract & county claim rate, disaster declarations) use years strictly before the exposure year.",
        "  Out-of-time split: test years are never used for fitting or calibration.",
        "Interpretation: PD is a long-run average annual frequency. Single-year A/E swings with catastrophe activity.",
    ], d.M, Inches(1.6), Inches(12.3), Inches(5.6), size=15)

    # 4. Performance
    s = d.slide("Model performance by split", "Performance")
    rows = []
    for sp in ("train", "calib", "test"):
        p = metrics.get("pd", {}).get(sp, {}); l = metrics.get("lgd", {}).get(sp, {})
        rows.append({"Split": sp.title(),
                     "PD: A/E claims": fmt_ratio(p.get("ae_frequency", np.nan)),
                     "PD: Gini": fmt_ratio(p.get("gini_binned", np.nan)),
                     "PD: Poisson dev / 1k PY": f"{p.get('poisson_deviance_per_1k_policy_years', np.nan):.2f}",
                     "LGD: actual mean": fmt_ratio(l.get("mean_actual_lgd", np.nan)),
                     "LGD: predicted mean": fmt_ratio(l.get("mean_predicted_lgd", np.nan)),
                     "LGD: RMSE": fmt_ratio(l.get("rmse", np.nan)),
                     "LGD: R²": fmt_ratio(l.get("r2", np.nan))})
    d.table(s, pd.DataFrame(rows), d.M, Inches(1.7), Inches(12.3), row_h=Inches(0.42), size=12)
    cal = metrics.get("pd", {}).get("calibration", {})
    notes = ["Gini: exposure-weighted Lorenz of claims ordered by predicted PD (1 = perfect ranking).",
             "Train metrics are in-sample; read calibration and test for honest performance."]
    if cal:
        notes.append(f"Before isotonic calibration, calibration-year A/E was {cal.get('calib_ae_before_calibration', np.nan):.2f}.")
    d.bullets(s, notes, d.M, Inches(3.8), Inches(12.3), Inches(2), size=13)

    # 5. PD calibration on test
    dec = ae_dir / "ae_pd_decile.csv"
    if dec.exists():
        s = d.slide(f"PD ranks risk out of time: actual vs expected frequency by PD decile ({split})", "Calibration")
        p = chart_dir / "pd_calibration.png"
        charts.calibration_chart(pd.read_csv(dec), p)
        d.image(s, p, d.M, Inches(1.6), Inches(7.4), Inches(5.6))
        d.bullets(s, ["Deciles are exposure-weighted: each holds ~10% of policy-years.",
                      "Points on the dashed line = calibrated; a rising pattern = PD ranks risk.",
                      "Catastrophe years shift all points up or down together; slope matters more than level."],
                  Inches(8.2), Inches(1.9), Inches(4.6), Inches(4), size=13)

    # 6-7. SHAP
    for name, label in (("pd", "PD (claim frequency)"), ("lgd", "LGD (paid ÷ EAD)")):
        img = shap_dir / f"{name}_beeswarm.png"
        if not img.exists():
            continue
        imp = pd.read_csv(shap_dir / f"{name}_importance.csv").head(5)
        s = d.slide(f"{label}: top drivers are {', '.join(imp['feature'].head(3))}", "SHAP")
        d.image(s, img, d.M, Inches(1.55), Inches(7.6), Inches(5.8))
        d.table(s, pd.DataFrame({"Feature": imp["feature"],
                                 "Mean |SHAP|": imp["mean_abs_shap"].map(lambda v: f"{v:.4f}")}),
                Inches(8.4), Inches(1.8), Inches(4.4), row_h=Inches(0.35), size=11)
        d.text(s, "Each dot is one training row; colour = feature value; position = push on the prediction.",
               Inches(8.4), Inches(4.2), Inches(4.4), Inches(1.2), size=12, color=INK_2)

    # 8+. A/E by cut
    for cut in cfg["ae"]["cuts"]:
        f = ae_dir / f"ae_{cut}.csv"
        if not f.exists():
            continue
        df = pretty_levels(fold_small_levels(ordered(pd.read_csv(f), cut), max_levels))
        s = d.slide(headline(df, cut), f"A/E · {CUT_LABELS.get(cut, cut)} · {split} years")
        p = chart_dir / f"ae_{cut}.png"
        charts.ae_dot_chart(df, p, width=6.0)
        d.image(s, p, Inches(0.3), Inches(1.5), Inches(6.0), Inches(5.9))
        n = len(df)
        rh = Inches(min(0.32, 5.6 / (n + 1)))
        d.table(s, ae_table(df), Inches(6.45), Inches(1.6), Inches(6.45), row_h=rh,
                size=8 if n > 12 else 10, bold_last=True)
        d.notes(s, "Loss A/E = actual paid ÷ Σ PD·LGD·EAD. Frequency A/E has a Poisson 95% CI. "
                   "Severity A/E = actual paid ÷ Σ predicted LGD × EAD over actual claims.")

    # Last. How to read
    s = d.slide("Reading these results", "Caveats")
    d.bullets(s, [
        "Loss A/E away from 1 in a single year is expected: flood losses are dominated by a few events (e.g. Harvey, Ian, Helene).",
        "Look for persistent patterns across years and cuts, not single-year levels.",
        "Frequency CIs assume independent claims; event clustering makes true uncertainty wider.",
        "Cells with claims but no matching exposure (attribute mismatch between datasets) add actual loss with zero expected.",
        "The model averages features within cells; within-cell variation is not captured by PD.",
        "Random forests cannot extrapolate beyond the training range of feature values or loss rates.",
    ], d.M, Inches(1.6), Inches(12.3), Inches(5.6), size=15)

    path = out_dir / "flood_ae_deck.pptx"
    d.save(path)
    log.info("deck: %s (%d slides)", path, len(d.prs.slides))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--max-levels", type=int, default=18)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(load_config(a.config), a.max_levels)


if __name__ == "__main__":
    main()

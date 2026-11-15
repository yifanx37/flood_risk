# flood-risk

NFIP flood loss model built on public OpenFEMA data:

```
OpenFEMA API ──► data/raw (parquet pages) ──► DuckDB ──► batched random forests ──► SHAP ──► A/E ──► PowerPoint deck
                                                 PD (claim frequency) × LGD (paid ÷ EAD) × EAD (coverage)
```

Everything after the download reads from DuckDB **in batches**, so memory stays flat whether you load two states or all of them.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                 # ~20s, runs the whole pipeline on synthetic data
```

In VS Code, open the folder and pick the interpreter in `.venv`. `.vscode/launch.json` has one launch config for each step.

## Run

```bash
python -m flood.data.download --states NC SC   # try a couple of states first (~15 min)
python -m flood.data.download                  # all states (config.yaml: states: all), several hours
python -m flood.pipeline                  # ingest -> diagnostics -> train -> score -> explain -> ae -> deck
```

The code is grouped into `flood.data` (download, ingest, database), `flood.modeling` (features, diagnostics, train, score, explain), and `flood.reporting` (A/E, charts, deck). To run a step individually, use `python -m flood.data.ingest`, `python -m flood.modeling.diagnostics`, `python -m flood.modeling.train`, `python -m flood.modeling.score`, `python -m flood.modeling.explain`, `python -m flood.reporting.ae`, or `python -m flood.reporting.deck`; each accepts `--config` and `--help`. Existing `python -m flood.<step>` commands and imports remain supported as compatibility aliases.

The downloader is **resumable**. Each dataset × state × year is its own folder, and each 10,000-row page is its own file. If a run is interrupted, rerun the same command and finished pages and partitions are skipped. A partition is marked done (`_SUCCESS`) only when its row count matches what the API reports.

| Scope | Policy terms | Claims | Disk (selected columns) |
|---|---|---|---|
| NC + SC | 4.9M | 160K | ~0.3 GB |
| All states | 74.7M | 2.7M | ~5 GB |

FEMA's bulk-file URLs return 403 to scripted clients, so the code pages through the API (`$filter` by state and year, `$orderby=id`, parquet format). With 6 workers a test pulled about 4,000 rows a second, which puts all states at roughly 5 hours. Set `download.max_workers` in `config.yaml` to change parallelism. 4–6 is polite.

## What gets built in DuckDB (`data/flood.duckdb`)

| Object | Grain | Notes |
|---|---|---|
| `stg_policies`, `stg_claims`, `stg_declarations` | views | Typed and cleaned. Zone, occupancy and band macros are shared, so policies and claims get identical bands |
| `policy_years` | view | Each policy term split into calendar years by days in force; cancellation ends exposure |
| `tract_year`, `global_history`, `county_history`, `tract_history` | tract/county × year | Prior-year history, **strictly before** the exposure year |
| `model_cells` | state × tract × zone × occupancy × construction era × coverage band × year | **PD table**: policy-years, EAD-years, claims, paid, exposure-weighted feature means, split |
| `claims_lgd` | one paid claim | **LGD table**: same features, `lgd = paid / EAD` capped at 1 |
| `cell_scores`, `claim_scores` | | Written by `flood.modeling.score` |
| `fs_*` | | FloodSmart workbooks loaded as-is, for reconciliation |

Set `features.cell_geo: county` for coarser cells, roughly 10× fewer rows.

## Model

**Expected loss = PD × LGD × EAD**

- **EAD**: building plus contents coverage.
- **PD**: expected paid-claim frequency per policy-year, from a random forest on `model_cells`. The target is claims ÷ policy-years, weighted by policy-years, so each leaf holds sum(claims)/sum(exposure). Public claims and policies **share no policy ID**, which is why PD is fitted on cells rather than on individual policies.
- **LGD**: (building + contents paid) ÷ EAD, from a random forest on paid claims only. Increased Cost of Compliance (ICC) payments are excluded because they're a separate coverage. EL = P(claim)·E[paid/EAD | claim]·EAD holds exactly, so fitting LGD on claims only doesn't need a selection correction.
- **Batched training** (`models/forest.py`): rows are assigned to batches by `hash(key, seed) % n_batches`, so every batch is a random cross-section of the data. Each batch adds `trees_per_batch` trees (scikit-learn `warm_start`). If there are fewer batches than `min_trees` requires, the batches are reshuffled with a new seed and cycled again.

### Look-ahead guards

1. **Out-of-time split**: train 2010–2019, calibration 2020–2021, test 2022–2025. The config refuses overlapping or out-of-order years, and training refuses rows whose split label doesn't match their year.
2. **Only fields known at rating time**: `floodZoneCurrent`, `nfipCommunityNumberCurrent` and the Risk Rating 2.0 `fullRiskPremium` are never downloaded. Post-loss claim fields (damage, cause, event, water depth) are kept for reporting, but `features.assert_no_leakage` refuses them as features.
3. **History uses prior years only**: SQL window `RANGE BETWEEN L PRECEDING AND 1 PRECEDING`. Declarations are joined on `year - L … year - 1`. Both are tested.
4. **No dynamic features by default** (`features.use_history: false`). Prior-claim and declaration history features are optional and **off**. Their values change year by year within a place, so the forest can learn "this county in this year" (that is, *which years were catastrophes*) instead of static risk. On real Delaware data (train 2010–2019, which includes Sandy in 2012):

   | | Expected claims per 1k policy-years: train → calib → test | Test frequency A/E (ideal 0.124) |
   |---|---|---|
   | With history | 9.0 → 1.6 → 11.8 (swings) | far off |
   | Without history (default) | 9.0 → 5.3 → 9.2 (stable) | **0.121** |

   If you turn history on, it's built as **relativities** (place prior rate ÷ portfolio prior rate over the same window), never as levels or counts that grow over time. `test_no_time_leak_out_of_time_level` guards that path on synthetic data.
5. **Drift check** (`flood.modeling.diagnostics`, also run inside `flood.modeling.train`): flags a feature that either trends with the calendar year inside the training window (Spearman ≥ 0.8 and a shift of at least 0.25 SD) or **shifts after the training window** by at least 0.25 SD. Results go to `models/metrics.json` and `outputs/feature_drift.csv`. On Delaware it flags basement/crawlspace, tenure, rental and coverage-to-value. Those are mostly changes in mix and coding around the October 2021 Risk Rating 2.0 switch. Review each flag, and drop features that shouldn't be carrying time.

### Calibration is off by default

Isotonic calibration on the calibration years is available (`pd_model.calibrate: true`), but it fits the level to whatever catastrophes did or didn't happen in that window. On the synthetic test, two quiet years cut every prediction to about a quarter. The forest's leaf means are already exposure-weighted claim rates, so the raw output is level-unbiased in-sample. If you turn calibration on, use a long window.

## Outputs

- `models/pd_model.joblib`, `models/lgd_model.joblib`, `models/metrics.json`: A/E, binned Gini and Poisson deviance by split for PD; RMSE, MAE, R² and mean actual vs predicted for LGD.
- `outputs/shap/`: beeswarm, importance and top-4 dependence plots for each model. SHAP runs on a weighted training sample.
- `outputs/ae/ae_<cut>.csv`: frequency A/E (with Poisson 95% CI), severity A/E and loss A/E. Cuts: state, zone, occupancy, construction era, coverage band, elevation-difference band, PD decile and year (set in `config.yaml → ae.cuts`; `ae.split` picks which split to report).
- `outputs/flood_ae_deck.pptx`: title, data, method, performance, PD calibration by decile, SHAP for PD and LGD, one slide per A/E cut (chart plus table), caveats.

## Reading the A/E

Flood losses are dominated by a few events. A single-year A/E far from 1 is expected: the model estimates a **long-run average** year, and the test window either does or doesn't contain a Harvey, Ian or Helene. Look for patterns that persist across cuts, and use the by-year slide to separate catastrophe swings from model error. Frequency confidence intervals assume independent claims, so the real uncertainty is wider.

## Known simplifications

- Claims are matched to cells on rated attributes. A claim whose attributes don't match any policy cell is still counted as actual loss, with zero expected. `flood.data.ingest` logs what share of paid loss that is.
- Exposure counts each policy record once. Condo association policies (one record covering many units) are flagged by `condo_assoc`, not expanded.
- The building deductible isn't used: the code-to-amount mapping isn't documented in the dataset.
- Random forests can't extrapolate beyond the range of feature values and loss rates seen in training.

## Validated on real data

Delaware, 2009–2025 (324K policy terms, about 2,000 paid claims), default config:

| Split | PD frequency A/E | PD Gini | LGD mean actual / predicted | LGD R² |
|---|---|---|---|---|
| Train 2010–19 | 1.00 | 0.84 | 0.065 / 0.066 | 0.42 |
| Calib 2020–21 | 0.92 | 0.52 | 0.102 / 0.074 | 0.21 |
| Test 2022–25 | 0.12 | 0.40 | 0.055 / 0.070 | 0.47 |

The test A/E of 0.12 is the correct long-run answer. Sandy (2012) produced 67 claims per 1k policy-years against about 2 in a normal year, so a long-run average model *should* over-predict quiet years. The ideal out-of-time A/E for those years is 0.124. Delaware is small, so expect very different numbers once you run all states.

## Tests

`tests/synthetic.py` writes fake raw data with the exact downloader layout and column names, and a planted signal. `pytest` runs every step on it and checks:

- exposure splitting across years
- history uses prior years only
- claims reconcile between tables
- predictions are in range
- out-of-time level is unbiased
- batching covers every row exactly once
- the leakage guards work
- the deck is produced

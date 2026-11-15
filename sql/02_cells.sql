-- ===========================================================================
-- 02 Exposure, history and the PD modelling table (model_cells).
-- Placeholders: {geo_expr} {lookback} {year_lo} {year_hi} {split_case}
--               {row_features} {cell_feature_aggs} {tract_join}
--
-- One cell = state x geo x zone x occupancy x construction era x coverage band
-- x calendar year. Exposure is measured in policy-years (a 1-year policy
-- running 1 Jul -> 1 Jul contributes 0.5 to each calendar year).
-- ===========================================================================

CREATE OR REPLACE MACRO construction_era_of(cy) AS CASE
    WHEN cy IS NULL THEN 'unknown'
    WHEN cy < 1975  THEN 'pre_1975'
    WHEN cy < 1995  THEN '1975_1994'
    WHEN cy < 2010  THEN '1995_2009'
    ELSE '2010_plus'
END;

CREATE OR REPLACE MACRO coverage_band_of(e) AS CASE
    WHEN e < 100000 THEN 'a_lt100k'
    WHEN e < 200000 THEN 'b_100_200k'
    WHEN e < 300000 THEN 'c_200_300k'
    WHEN e < 400000 THEN 'd_300_400k'
    ELSE 'e_400k_plus'
END;

CREATE OR REPLACE MACRO elev_band_of(x) AS CASE
    WHEN x IS NULL THEN 'unknown'
    WHEN x < -2   THEN 'a_below_-2ft'
    WHEN x < 0    THEN 'b_-2_0ft'
    WHEN x < 2    THEN 'c_0_2ft'
    WHEN x < 5    THEN 'd_2_5ft'
    ELSE 'e_5ft_plus'
END;

-- ---------------------------------------------------------------------------
-- Policy terms split into calendar-year pieces.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW policy_years AS
WITH exploded AS (
    SELECT p.*, unnest(range(year(eff_date), year(end_date - INTERVAL 1 DAY) + 1)) AS year
    FROM stg_policies p
    WHERE end_date > eff_date
      AND date_diff('day', eff_date, end_date) <= 3 * 366   -- drop corrupt multi-decade terms
)
SELECT *,
    date_diff('day', greatest(eff_date, make_date(CAST(year AS INT), 1, 1)),
                     least(end_date, make_date(CAST(year AS INT) + 1, 1, 1))) / 365.25 AS frac
FROM exploded
WHERE year BETWEEN {year_lo} - {lookback} AND {year_hi};

-- ---------------------------------------------------------------------------
-- Tract / county by year: exposure and paid claims (for history features).
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE tract_year AS
WITH e AS (
    SELECT tract, county, CAST(year AS INT) AS year, sum(frac) AS exposure
    FROM policy_years WHERE frac > 0 AND year >= {history_start} GROUP BY ALL
), c AS (
    SELECT tract, county, year, count(*) AS claims
    FROM stg_claims WHERE paid > 0 AND year BETWEEN greatest({year_lo} - {lookback}, {history_start}) AND {year_hi}
    GROUP BY ALL
)
SELECT coalesce(e.tract, c.tract) AS tract, coalesce(e.county, c.county) AS county,
       coalesce(e.year, c.year) AS year,
       coalesce(e.exposure, 0) AS exposure, coalesce(c.claims, 0) AS claims
FROM e FULL OUTER JOIN c ON e.tract = c.tract AND e.year = c.year;

-- History is stored both as an absolute prior rate (for reference) and as a
-- RELATIVITY to the all-portfolio prior rate over the same window. Only the
-- relativities are model features: an absolute prior rate rises after any
-- catastrophe year, so a forest would learn "recent cat" as "risky place" and
-- carry that level into later years. Relativities keep the cross-sectional
-- ranking and drop the time level.
CREATE OR REPLACE TABLE global_history AS
WITH g AS (SELECT year, sum(exposure) AS exposure, sum(claims) AS claims FROM tract_year GROUP BY year)
SELECT year,
    sum(claims) OVER w / nullif(sum(exposure) OVER w, 0) AS global_prior_rate
FROM g
WINDOW w AS (ORDER BY year RANGE BETWEEN {lookback} PRECEDING AND 1 PRECEDING);

CREATE OR REPLACE TABLE county_history AS
WITH cy AS (
    SELECT county, year, sum(exposure) AS exposure, sum(claims) AS claims
    FROM tract_year GROUP BY ALL
), hist AS (
    SELECT county, year,
        sum(claims)   OVER w AS prior_claims,
        sum(exposure) OVER w AS prior_exposure
    FROM cy
    WINDOW w AS (PARTITION BY county ORDER BY year
                 RANGE BETWEEN {lookback} PRECEDING AND 1 PRECEDING)
), decl AS (
    SELECT h.county, h.year, count(DISTINCT d.disaster_number) AS n_decl
    FROM hist h LEFT JOIN stg_declarations d
      ON d.county = h.county AND d.year BETWEEN h.year - {lookback} AND h.year - 1
    GROUP BY ALL
), base AS (
    SELECT h.county, h.year,
        -- credibility-weighted toward the portfolio rate (k = 200 policy-years)
        (coalesce(h.prior_claims, 0) + 200 * g.global_prior_rate)
            / (coalesce(h.prior_exposure, 0) + 200)       AS county_prior_rate,
        g.global_prior_rate,
        coalesce(decl.n_decl, 0)                          AS n_decl
    FROM hist h
    LEFT JOIN decl USING (county, year)
    LEFT JOIN global_history g USING (year)
)
SELECT county, year, county_prior_rate, global_prior_rate,
    county_prior_rate / nullif(global_prior_rate, 0)      AS county_prior_rel,
    n_decl                                                AS county_prior_decl_n,
    n_decl / nullif(avg(n_decl) OVER (PARTITION BY year), 0) AS county_decl_rel
FROM base;

CREATE OR REPLACE TABLE tract_history AS
WITH hist AS (
    SELECT tract, county, year,
        sum(claims)   OVER w AS prior_claims,
        sum(exposure) OVER w AS prior_exposure,
        count(*)      OVER w AS prior_years
    FROM tract_year
    WINDOW w AS (PARTITION BY tract ORDER BY year
                 RANGE BETWEEN {lookback} PRECEDING AND 1 PRECEDING)
)
SELECT h.tract, h.year,
    -- credibility-weighted toward the county's own prior rate (k = 20 policy-years)
    (coalesce(h.prior_claims, 0) + 20 * coalesce(ch.county_prior_rate, 0))
        / (coalesce(h.prior_exposure, 0) + 20)  AS tract_prior_rate,
    (coalesce(h.prior_claims, 0) + 20 * coalesce(ch.county_prior_rate, 0))
        / (coalesce(h.prior_exposure, 0) + 20)
        / nullif(ch.global_prior_rate, 0)       AS tract_prior_rel,
    -- average ANNUAL policy-years behind the tract rate. Not the total: the
    -- total grows every year until the window fills, which turns it into a
    -- hidden calendar-year counter the forest uses to memorise cat years.
    ln(1 + coalesce(h.prior_exposure / nullif(h.prior_years, 0), 0)) AS tract_prior_logexp
FROM hist h LEFT JOIN county_history ch USING (county, year);

-- ---------------------------------------------------------------------------
-- model_cells: exposure side + claims side, joined on the cell key.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE model_cells AS
WITH py AS (
    SELECT state, {geo_expr} AS geo, county, zone_group, occupancy_group,
        construction_era_of(construction_year) AS construction_era,
        coverage_band_of(ead) AS coverage_band,
        CAST(year AS INT) AS year, frac, ead,
        {row_features}
    FROM policy_years
    WHERE year BETWEEN {year_lo} AND {year_hi} AND frac > 0
), exp_cells AS (
    SELECT state, geo, any_value(county) AS county, zone_group, occupancy_group,
        construction_era, coverage_band, year,
        sum(frac)       AS exposure,        -- policy-years
        sum(frac * ead) AS ead_years,       -- EAD x time at risk
        count(*)        AS n_policy_rows,
        {cell_feature_aggs}
    FROM py GROUP BY state, geo, zone_group, occupancy_group, construction_era, coverage_band, year
), clm AS (
    SELECT state, {geo_expr} AS geo, any_value(county) AS county, zone_group, occupancy_group,
        construction_era_of(construction_year) AS construction_era,
        coverage_band_of(ead) AS coverage_band, year,
        count(*) AS claims, sum(paid) AS paid, sum(ead) AS claim_ead
    FROM stg_claims
    WHERE paid > 0 AND year BETWEEN {year_lo} AND {year_hi}
    GROUP BY state, geo, zone_group, occupancy_group, construction_era, coverage_band, year
)
SELECT
    concat_ws('|', k.state, k.geo, k.zone_group, k.occupancy_group, k.construction_era,
              k.coverage_band, CAST(k.year AS VARCHAR))           AS row_key,
    k.*,
    {split_case}                                                 AS split,
    elev_band_of(k.elev_diff)                                    AS elev_diff_band,
    ch.county_prior_rate, ch.county_prior_rel, ch.county_decl_rel
    {tract_cols}
FROM (
    SELECT
        coalesce(e.state, c.state) AS state, coalesce(e.geo, c.geo) AS geo,
        coalesce(e.county, c.county) AS county,
        coalesce(e.zone_group, c.zone_group) AS zone_group,
        coalesce(e.occupancy_group, c.occupancy_group) AS occupancy_group,
        coalesce(e.construction_era, c.construction_era) AS construction_era,
        coalesce(e.coverage_band, c.coverage_band) AS coverage_band,
        coalesce(e.year, c.year) AS year,
        coalesce(e.exposure, 0) AS exposure, coalesce(e.ead_years, 0) AS ead_years,
        coalesce(e.n_policy_rows, 0) AS n_policy_rows,
        coalesce(c.claims, 0) AS claims, coalesce(c.paid, 0) AS paid,
        coalesce(c.claim_ead, 0) AS claim_ead,
        e.* EXCLUDE (state, geo, county, zone_group, occupancy_group, construction_era,
                     coverage_band, year, exposure, ead_years, n_policy_rows)
    FROM exp_cells e FULL OUTER JOIN clm c
      USING (state, geo, zone_group, occupancy_group, construction_era, coverage_band, year)
) k
LEFT JOIN county_history ch ON ch.county = k.county AND ch.year = k.year
{tract_join};

-- ---------------------------------------------------------------------------
-- claims_lgd: one row per paid claim, same features, target = paid / EAD.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE claims_lgd AS
WITH c AS (
    SELECT claim_id, state, {geo_expr} AS geo, tract, county, zone_group, occupancy_group,
        construction_era_of(construction_year) AS construction_era,
        coverage_band_of(ead) AS coverage_band, year, paid, ead,
        least(paid / ead, 1.0) AS lgd,
        {row_features}
    FROM stg_claims
    WHERE paid > 0 AND ead > 0 AND year BETWEEN {year_lo} AND {year_hi}
)
SELECT c.*,
    CASE WHEN c.year BETWEEN {train_lo} AND {train_hi} THEN 'train'
         WHEN c.year BETWEEN {calib_lo} AND {calib_hi} THEN 'calib'
         WHEN c.year BETWEEN {test_lo}  AND {test_hi}  THEN 'test'
         ELSE 'other' END AS split,
    elev_band_of(c.elev_diff) AS elev_diff_band,
    ch.county_prior_rate, ch.county_prior_rel, ch.county_decl_rel,
    th.tract_prior_rate, th.tract_prior_rel, th.tract_prior_logexp
FROM c
LEFT JOIN county_history ch ON ch.county = c.county AND ch.year = c.year
LEFT JOIN tract_history  th ON th.tract  = c.tract  AND th.year = c.year;

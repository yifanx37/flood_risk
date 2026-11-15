-- ===========================================================================
-- 01 Staging: typed, cleaned views over the raw parquet pages.
-- Placeholders filled by flood.data.ingest: {raw}
-- Views (not tables) so 75M policy rows are never copied; DuckDB streams them.
-- ===========================================================================

-- Banding macros shared by policies and claims so both are cut identically.

CREATE OR REPLACE MACRO zone_group_of(z) AS CASE
    WHEN upper(trim(z)) LIKE 'V%'                                      THEN 'V'
    WHEN upper(trim(z)) LIKE 'AH%' OR upper(trim(z)) LIKE 'AO%'        THEN 'AH_AO'
    WHEN regexp_matches(upper(trim(z)), '^A(E|0?[1-9]|[12][0-9]|30)$') THEN 'AE'
    WHEN upper(trim(z)) LIKE 'A%'                                      THEN 'A_other'
    WHEN upper(trim(z)) IN ('B', 'C', 'X')                             THEN 'X'
    ELSE 'D_unknown'
END;

CREATE OR REPLACE MACRO occupancy_group_of(o) AS CASE
    WHEN o IN (1, 11)             THEN 'single_family'
    WHEN o IN (2, 12)             THEN 'two_to_four'
    WHEN o IN (3, 13, 14, 15, 16) THEN 'other_residential'
    WHEN o IN (4, 6, 17, 18, 19)  THEN 'non_residential'
    ELSE 'unknown'
END;

CREATE OR REPLACE VIEW stg_policies AS
WITH r AS (
    SELECT * FROM read_parquet('{raw}/openfema/policies/*/*/*.parquet',
                               hive_partitioning = true, union_by_name = true)
)
SELECT
    CAST(id AS BIGINT)                                         AS policy_id,
    CAST(propertyState AS VARCHAR)                             AS state,
    CAST(censusGeoid AS VARCHAR)                               AS geoid,
    substr(CAST(censusGeoid AS VARCHAR), 1, 11)                AS tract,
    substr(CAST(censusGeoid AS VARCHAR), 1, 5)                 AS county,
    CAST(policyEffectiveDate AS DATE)                          AS eff_date,
    -- exposure ends at termination or cancellation, whichever is first
    least(CAST(policyTerminationDate AS DATE),
          coalesce(CAST(cancellationDateOfFloodPolicy AS DATE),
                   CAST(policyTerminationDate AS DATE)))       AS end_date,
    zone_group_of(ratedFloodZone)                              AS zone_group,
    occupancy_group_of(occupancyType)                          AS occupancy_group,
    CASE WHEN year(CAST(originalConstructionDate AS DATE)) BETWEEN 1700 AND 2030
         THEN year(CAST(originalConstructionDate AS DATE)) END AS construction_year,
    year(CAST(originalNBDate AS DATE))                         AS first_policy_year,
    coalesce(CAST(totalBuildingInsuranceCoverage AS DOUBLE), 0) AS cov_bldg,
    coalesce(CAST(totalContentsInsuranceCoverage AS DOUBLE), 0) AS cov_cont,
    coalesce(CAST(totalBuildingInsuranceCoverage AS DOUBLE), 0)
      + coalesce(CAST(totalContentsInsuranceCoverage AS DOUBLE), 0) AS ead,
    CASE WHEN buildingReplacementCost > 0 THEN CAST(buildingReplacementCost AS DOUBLE) END AS rcv,
    -- 999 / -999 style codes mean "not available"
    CASE WHEN abs(elevationDifference) < 900 THEN CAST(elevationDifference AS DOUBLE) END AS elev_diff,
    CAST(numberOfFloorsInInsuredBuilding AS DOUBLE)            AS floors,
    CAST(elevatedBuildingIndicator AS INT)                     AS elevated,
    CAST(primaryResidenceIndicator AS INT)                     AS primary_res,
    CAST(postFIRMConstructionIndicator AS INT)                 AS post_firm,
    CAST(coalesce(crsClassCode, 10) AS DOUBLE)                 AS crs_class,
    CASE WHEN TRY_CAST(basementEnclosureCrawlspaceType AS INT) IN (1, 2) THEN 1 ELSE 0 END AS has_basement,
    CASE WHEN TRY_CAST(basementEnclosureCrawlspaceType AS INT) IN (3, 4) THEN 1 ELSE 0 END AS has_crawlspace,
    CAST(coalesce(rentalPropertyIndicator, false) AS INT)      AS rental,
    CAST(coalesce(floodproofedIndicator, false) AS INT)        AS floodproofed,
    CASE WHEN upper(coalesce(condominiumCoverageTypeCode, 'N')) IN ('N', 'U') THEN 0 ELSE 1 END AS condo_assoc,
    CAST(latitude AS DOUBLE)                                   AS lat,
    CAST(longitude AS DOUBLE)                                  AS lon,
    CAST(totalInsurancePremiumOfThePolicy AS DOUBLE)           AS premium   -- reporting only
FROM r
WHERE policyEffectiveDate IS NOT NULL AND policyTerminationDate IS NOT NULL;


CREATE OR REPLACE VIEW stg_claims AS
WITH r AS (
    SELECT * FROM read_parquet('{raw}/openfema/claims/*/*/*.parquet',
                               hive_partitioning = true, union_by_name = true)
)
SELECT
    CAST(id AS BIGINT)                                         AS claim_id,
    CAST(r.state AS VARCHAR)                                   AS state,
    CAST(censusGeoid AS VARCHAR)                               AS geoid,
    substr(CAST(censusGeoid AS VARCHAR), 1, 11)                AS tract,
    coalesce(substr(CAST(censusGeoid AS VARCHAR), 1, 5), CAST(countyCode AS VARCHAR)) AS county,
    CAST(dateOfLoss AS DATE)                                   AS loss_date,
    CAST(yearOfLoss AS INT)                                    AS year,
    zone_group_of(ratedFloodZone)                              AS zone_group,
    occupancy_group_of(occupancyType)                          AS occupancy_group,
    CASE WHEN year(CAST(originalConstructionDate AS DATE)) BETWEEN 1700 AND 2030
         THEN year(CAST(originalConstructionDate AS DATE)) END AS construction_year,
    year(CAST(originalNBDate AS DATE))                         AS first_policy_year,
    coalesce(CAST(totalBuildingInsuranceCoverage AS DOUBLE), 0) AS cov_bldg,
    coalesce(CAST(totalContentsInsuranceCoverage AS DOUBLE), 0) AS cov_cont,
    coalesce(CAST(totalBuildingInsuranceCoverage AS DOUBLE), 0)
      + coalesce(CAST(totalContentsInsuranceCoverage AS DOUBLE), 0) AS ead,
    CASE WHEN buildingReplacementCost > 0 THEN CAST(buildingReplacementCost AS DOUBLE) END AS rcv,
    CASE WHEN abs(elevationDifference) < 900 THEN CAST(elevationDifference AS DOUBLE) END AS elev_diff,
    CAST(numberOfFloorsInTheInsuredBuilding AS DOUBLE)         AS floors,
    CAST(elevatedBuildingIndicator AS INT)                     AS elevated,
    CAST(primaryResidenceIndicator AS INT)                     AS primary_res,
    CAST(postFIRMConstructionIndicator AS INT)                 AS post_firm,
    CAST(coalesce(crsClassCode, 10) AS DOUBLE)                 AS crs_class,
    CASE WHEN TRY_CAST(basementEnclosureCrawlspaceType AS INT) IN (1, 2) THEN 1 ELSE 0 END AS has_basement,
    CASE WHEN TRY_CAST(basementEnclosureCrawlspaceType AS INT) IN (3, 4) THEN 1 ELSE 0 END AS has_crawlspace,
    CAST(coalesce(rentalPropertyIndicator, false) AS INT)      AS rental,
    CAST(coalesce(floodproofedIndicator, false) AS INT)        AS floodproofed,
    CASE WHEN upper(coalesce(condominiumCoverageTypeCode, 'N')) IN ('N', 'U') THEN 0 ELSE 1 END AS condo_assoc,
    CAST(latitude AS DOUBLE)                                   AS lat,
    CAST(longitude AS DOUBLE)                                  AS lon,
    -- outcome (ICC excluded: it is a separate coverage, not flood damage)
    coalesce(CAST(amountPaidOnBuildingClaim AS DOUBLE), 0)
      + coalesce(CAST(amountPaidOnContentsClaim AS DOUBLE), 0) AS paid,
    -- post-loss fields: reporting only, banned from features
    CAST(buildingDamageAmount AS DOUBLE)                       AS building_damage,
    CAST(floodEvent AS VARCHAR)                                AS flood_event,
    CAST(causeOfDamage AS VARCHAR)                             AS cause_of_damage
FROM r
WHERE yearOfLoss IS NOT NULL;


CREATE OR REPLACE VIEW stg_declarations AS
SELECT
    CAST(disasterNumber AS INT)                                AS disaster_number,
    CAST(declarationDate AS DATE)                              AS declaration_date,
    year(CAST(declarationDate AS DATE))                        AS year,
    CAST(incidentType AS VARCHAR)                              AS incident_type,
    lpad(CAST(fipsStateCode AS VARCHAR), 2, '0')
      || lpad(CAST(fipsCountyCode AS VARCHAR), 3, '0')         AS county
FROM read_parquet('{raw}/openfema/declarations/*.parquet', union_by_name = true)
WHERE incidentType IN ('Flood', 'Hurricane', 'Coastal Storm', 'Severe Storm',
                       'Severe Storm(s)', 'Tropical Storm', 'Typhoon', 'Dam/Levee Break')
  AND CAST(fipsCountyCode AS VARCHAR) NOT IN ('0', '000');

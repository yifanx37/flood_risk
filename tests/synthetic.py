"""
Synthetic raw data in exactly the layout and column names the downloader writes.
Used by the tests so the full pipeline runs with no network access.

Signal planted: lower elevation difference and V/AE zones raise claim frequency;
lower elevation difference also raises LGD; some years are catastrophe years.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ZONES = np.array(["AE", "A", "V", "X", "AO", "A12", "VE", "C"])
ZONE_P = np.array([0.32, 0.08, 0.04, 0.38, 0.04, 0.04, 0.04, 0.06])
ZONE_MULT = {"AE": 1.5, "A12": 1.5, "A": 1.3, "V": 2.2, "VE": 2.2, "X": 0.5, "C": 0.5, "AO": 1.0}
CAT_YEARS = {2011: 3.0, 2016: 3.5, 2018: 4.0, 2024: 3.0}


def make(raw: Path, n_policies_per_year: int = 3000, years=(2009, 2025), seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    states = {"NC": "37", "SC": "45"}
    tracts = []
    for st, fips in states.items():
        for c in range(6):
            for t in range(12):
                tracts.append((st, f"{fips}{c * 2 + 1:03d}{t:06d}", rng.normal(0, 0.4)))
    pol_id, clm_id = 1, 1
    for y in range(years[0], years[1] + 1):
        n = n_policies_per_year
        tix = rng.integers(0, len(tracts), n)
        st = np.array([tracts[i][0] for i in tix])
        geo = np.array([tracts[i][1] + str(rng.integers(1, 4)) for i in tix])
        tract_eff = np.array([tracts[i][2] for i in tix])
        zone = rng.choice(ZONES, n, p=ZONE_P)
        elev = np.round(rng.normal(1, 3, n), 1)
        elev[rng.random(n) < 0.3] = np.nan
        eff = pd.to_datetime(f"{y}-01-01") + pd.to_timedelta(rng.integers(0, 365, n), "D")
        term = eff + pd.DateOffset(years=1)
        canc = pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns]")
        cmask = rng.random(n) < 0.05
        canc[cmask] = (eff[cmask] + pd.to_timedelta(rng.integers(30, 300, cmask.sum()), "D")).values
        cov_b = rng.choice([100e3, 150e3, 200e3, 250e3], n)
        cov_c = rng.choice([0, 25e3, 50e3, 100e3], n)
        cons = rng.integers(1940, y + 1, n)
        occ = rng.choice([1, 11, 2, 3, 4, 15], n, p=[0.4, 0.3, 0.1, 0.1, 0.05, 0.05])
        pol = pd.DataFrame({
            "id": np.arange(pol_id, pol_id + n), "policyEffectiveDate": eff,
            "policyTerminationDate": term, "cancellationDateOfFloodPolicy": canc.values,
            "policyCount": 1, "propertyState": st, "censusGeoid": geo,
            "reportedZipCode": "00000", "latitude": 35.0 + rng.normal(0, 1, n).round(1),
            "longitude": -78.0 + rng.normal(0, 1, n).round(1), "ratedFloodZone": zone,
            "occupancyType": occ, "originalConstructionDate": pd.to_datetime(cons.astype(str) + "-01-01"),
            "originalNBDate": eff - pd.to_timedelta(rng.integers(0, 3000, n), "D"),
            "totalBuildingInsuranceCoverage": cov_b, "totalContentsInsuranceCoverage": cov_c,
            "buildingReplacementCost": cov_b * rng.uniform(1.0, 1.6, n),
            "elevationDifference": np.where(np.isnan(elev), 999, elev),
            "baseFloodElevation": 8.0, "lowestFloorElevation": 9.0, "lowestAdjacentGrade": 7.0,
            "elevatedBuildingIndicator": rng.random(n) < 0.3,
            "numberOfFloorsInInsuredBuilding": rng.integers(1, 4, n),
            "primaryResidenceIndicator": rng.random(n) < 0.7,
            "postFIRMConstructionIndicator": cons > 1975, "crsClassCode": rng.choice([5, 6, 7, 8, 10], n),
            "buildingDeductibleCode": "2", "basementEnclosureCrawlspaceType": rng.choice([0, 1, 2, 3, 4], n),
            "condominiumCoverageTypeCode": "N", "rentalPropertyIndicator": rng.random(n) < 0.2,
            "floodproofedIndicator": False, "totalInsurancePremiumOfThePolicy": rng.uniform(400, 3000, n),
            "nfipRatedCommunityNumber": "370000",
        })
        for s_, g in pol.groupby("propertyState"):
            out = raw / "openfema" / "policies" / f"state={s_}" / f"year={y}"
            out.mkdir(parents=True, exist_ok=True)
            g.drop(columns="propertyState").assign(propertyState=s_).to_parquet(out / "part-00000.parquet", index=False)
            (out / "_SUCCESS").write_text('{"rows": %d}' % len(g))
        pol_id += n

        # claims from these policies; catastrophe shocks apply by LOSS year
        loss_offset = rng.integers(0, 365, n)
        loss_all = eff + pd.to_timedelta(loss_offset, "D")
        cat = np.array([CAT_YEARS.get(ly, 1.0) for ly in loss_all.year])
        e = np.nan_to_num(elev, nan=0.5)
        rate = 0.02 * np.array([ZONE_MULT[z] for z in zone]) * np.exp(-0.25 * e + tract_eff) * cat
        hit = rng.random(n) < np.clip(rate, 0, 0.9)
        k = hit.sum()
        if k == 0:
            continue
        loss_date = loss_all[hit]
        lgd = np.clip(rng.beta(2, 5, k) * np.exp(-0.08 * e[hit]), 0.01, 1.0)
        ead = cov_b[hit] + cov_c[hit]
        p = pol[hit].reset_index(drop=True)
        clm = pd.DataFrame({
            "id": np.arange(clm_id, clm_id + k), "dateOfLoss": loss_date,
            "yearOfLoss": loss_date.year, "state": p["propertyState"],
            "countyCode": p["censusGeoid"].str[:5], "censusGeoid": p["censusGeoid"],
            "reportedZipCode": "00000", "latitude": p["latitude"], "longitude": p["longitude"],
            "ratedFloodZone": p["ratedFloodZone"], "occupancyType": p["occupancyType"],
            "originalConstructionDate": p["originalConstructionDate"], "originalNBDate": p["originalNBDate"],
            "totalBuildingInsuranceCoverage": p["totalBuildingInsuranceCoverage"],
            "totalContentsInsuranceCoverage": p["totalContentsInsuranceCoverage"],
            "buildingReplacementCost": p["buildingReplacementCost"],
            "elevationDifference": p["elevationDifference"], "baseFloodElevation": 8.0,
            "lowestFloorElevation": 9.0, "lowestAdjacentGrade": 7.0,
            "elevatedBuildingIndicator": p["elevatedBuildingIndicator"],
            "numberOfFloorsInTheInsuredBuilding": p["numberOfFloorsInInsuredBuilding"],
            "primaryResidenceIndicator": p["primaryResidenceIndicator"],
            "postFIRMConstructionIndicator": p["postFIRMConstructionIndicator"],
            "crsClassCode": p["crsClassCode"], "buildingDeductibleCode": "2",
            "basementEnclosureCrawlspaceType": p["basementEnclosureCrawlspaceType"],
            "condominiumCoverageTypeCode": "N", "rentalPropertyIndicator": p["rentalPropertyIndicator"],
            "floodproofedIndicator": False, "policyCount": 1, "nfipRatedCommunityNumber": "370000",
            "amountPaidOnBuildingClaim": lgd * ead * 0.8, "amountPaidOnContentsClaim": lgd * ead * 0.2,
            "amountPaidOnIncreasedCostOfComplianceClaim": 0.0,
            "buildingDamageAmount": lgd * ead * 1.1, "contentsDamageAmount": 0.0,
            "causeOfDamage": "4", "floodEvent": None, "eventDesignationNumber": None,
        })
        # some claims closed without payment
        z = rng.random(k) < 0.15
        clm.loc[z, ["amountPaidOnBuildingClaim", "amountPaidOnContentsClaim"]] = 0.0
        for (s_, yy), g in clm.groupby(["state", "yearOfLoss"]):
            out = raw / "openfema" / "claims" / f"state={s_}" / f"year={yy}"
            out.mkdir(parents=True, exist_ok=True)
            g.drop(columns="state").assign(state=s_).to_parquet(
                out / f"part-{len(list(out.glob('*.parquet'))):05d}.parquet", index=False)
        clm_id += k

    decl = pd.DataFrame({
        "id": [f"d{i}" for i in range(40)], "disasterNumber": np.arange(4000, 4040),
        "femaDeclarationString": "DR", "declarationType": "DR",
        "declarationDate": pd.to_datetime([f"{y}-09-15" for y in rng.choice(list(CAT_YEARS) + [2012, 2015], 40)]),
        "incidentType": rng.choice(["Hurricane", "Flood", "Fire"], 40),
        "incidentBeginDate": pd.NaT, "incidentEndDate": pd.NaT,
        "fipsStateCode": rng.choice(["37", "45"], 40),
        "fipsCountyCode": [f"{c * 2 + 1:03d}" for c in rng.integers(0, 6, 40)],
        "designatedArea": "X County", "state": "NC"})
    out = raw / "openfema" / "declarations"
    out.mkdir(parents=True, exist_ok=True)
    decl.to_parquet(out / "part-00000.parquet", index=False)

"""
Resumable downloader for the OpenFEMA NFIP datasets and supporting files.

Layout written under data/raw/:
    openfema/claims/state=NC/year=2018/part-00000.parquet ...   (+ _SUCCESS)
    openfema/policies/state=NC/year=2018/part-00000.parquet ... (+ _SUCCESS)
    openfema/declarations/part-00000.parquet ...                (+ _SUCCESS)
    floodsmart/*.xlsx

Every page is its own file, so a crash or Ctrl-C loses at most one page. Rerun
the same command and finished pages/partitions are skipped.

    python -m flood.data.download                      # everything in config.yaml
    python -m flood.data.download --states NC SC --years 2015 2016
    python -m flood.data.download --only claims
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import pyarrow.parquet as pq
import requests

from flood.config import load_config

log = logging.getLogger("flood.data.download")

API = "https://www.fema.gov/api/open"
FLOODSMART_PAGE = "https://agents.floodsmart.gov/flood-maps-and-data/flood-insurance-data"

STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH",
    "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT",
    "VT", "VA", "WA", "WV", "WI", "WY", "PR", "VI", "GU", "AS", "MP",
]

# Fields known when the policy is written, plus what is needed to measure exposure.
# Do NOT add floodZoneCurrent / nfipCommunityNumberCurrent / fullRiskPremium: they
# reflect today's maps or rating and leak the future into older policy years.
POLICY_FIELDS = [
    "id", "policyEffectiveDate", "policyTerminationDate", "cancellationDateOfFloodPolicy",
    "policyCount", "propertyState", "censusGeoid", "reportedZipCode", "latitude", "longitude",
    "ratedFloodZone", "occupancyType", "originalConstructionDate", "originalNBDate",
    "totalBuildingInsuranceCoverage", "totalContentsInsuranceCoverage", "buildingReplacementCost",
    "elevationDifference", "baseFloodElevation", "lowestFloorElevation", "lowestAdjacentGrade",
    "elevatedBuildingIndicator", "numberOfFloorsInInsuredBuilding", "primaryResidenceIndicator",
    "postFIRMConstructionIndicator", "crsClassCode", "buildingDeductibleCode",
    "basementEnclosureCrawlspaceType", "condominiumCoverageTypeCode", "rentalPropertyIndicator",
    "floodproofedIndicator", "totalInsurancePremiumOfThePolicy", "nfipRatedCommunityNumber",
]

# Claims carry the same rating attributes as of the loss, plus the outcome.
# Post-loss fields (damage, cause, event) are kept for reporting only; features.py
# refuses to use them.
CLAIM_FIELDS = [
    "id", "dateOfLoss", "yearOfLoss", "state", "countyCode", "censusGeoid", "reportedZipCode",
    "latitude", "longitude", "ratedFloodZone", "occupancyType", "originalConstructionDate",
    "originalNBDate", "totalBuildingInsuranceCoverage", "totalContentsInsuranceCoverage",
    "buildingReplacementCost", "elevationDifference", "baseFloodElevation",
    "lowestFloorElevation", "lowestAdjacentGrade", "elevatedBuildingIndicator",
    "numberOfFloorsInTheInsuredBuilding", "primaryResidenceIndicator",
    "postFIRMConstructionIndicator", "crsClassCode", "buildingDeductibleCode",
    "basementEnclosureCrawlspaceType", "condominiumCoverageTypeCode", "rentalPropertyIndicator",
    "floodproofedIndicator", "policyCount", "nfipRatedCommunityNumber",
    "amountPaidOnBuildingClaim", "amountPaidOnContentsClaim",
    "amountPaidOnIncreasedCostOfComplianceClaim",
    "buildingDamageAmount", "contentsDamageAmount", "causeOfDamage", "floodEvent",
    "eventDesignationNumber",
]

DECLARATION_FIELDS = [
    "id", "disasterNumber", "femaDeclarationString", "declarationType", "declarationDate",
    "incidentType", "incidentBeginDate", "incidentEndDate", "fipsStateCode", "fipsCountyCode",
    "designatedArea", "state",
]

DATASETS = {
    # name: (version, entity, state field, year filter builder, fields)
    "claims": ("v3", "NfipClaims", "state",
               lambda y: f"yearOfLoss eq {y}", CLAIM_FIELDS),
    "policies": ("v3", "NfipPolicies", "propertyState",
                 lambda y: (f"policyEffectiveDate ge '{y}-01-01T00:00:00.000Z' and "
                            f"policyEffectiveDate lt '{y + 1}-01-01T00:00:00.000Z'"),
                 POLICY_FIELDS),
}

_session_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_session_local, "s"):
        s = requests.Session()
        s.headers["User-Agent"] = "flood-risk-research/1.0"
        _session_local.s = s
    return _session_local.s


def _get(url: str, params: dict, timeout: int, retries: int) -> requests.Response:
    # OpenFEMA expects literal $-prefixed keys; build the query string ourselves.
    qs = "&".join(f"{k}={quote(str(v), safe=',')}" for k, v in params.items())
    full = f"{url}?{qs}"
    for attempt in range(retries):
        try:
            r = _session().get(full, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
        except (requests.RequestException, requests.HTTPError) as e:
            wait = min(120, 2 ** attempt + random.random() * 2)
            log.warning("retry %d/%d in %.0fs: %s (%s)", attempt + 1, retries, wait, e, full[:160])
            time.sleep(wait)
    raise RuntimeError(f"giving up after {retries} attempts: {full[:200]}")


def _count(url: str, flt: str | None, timeout: int, retries: int) -> int:
    params = {"$top": 1, "$select": "id" if "Nfip" in url else "disasterNumber",
              "$inlinecount": "allpages"}
    if flt:
        params["$filter"] = flt
    return int(_get(url, params, timeout, retries).json()["metadata"]["count"])


def download_partition(out_dir: Path, url: str, flt: str | None, fields: list[str],
                       order_by: str, page_size: int, timeout: int, retries: int) -> int:
    """Download one filtered slice page by page. Returns row count. Idempotent."""
    done = out_dir / "_SUCCESS"
    if done.exists():
        return json.loads(done.read_text())["rows"]
    out_dir.mkdir(parents=True, exist_ok=True)
    n = _count(url, flt, timeout, retries)
    pages = (n + page_size - 1) // page_size
    rows = 0
    for p in range(pages):
        part = out_dir / f"part-{p:05d}.parquet"
        if part.exists():
            rows += pq.ParquetFile(part).metadata.num_rows
            continue
        params = {"$top": page_size, "$skip": p * page_size, "$orderby": order_by,
                  "$select": ",".join(fields), "$format": "parquet"}
        if flt:
            params["$filter"] = flt
        r = _get(url, params, timeout, retries)
        if not r.content:
            break
        table = pq.read_table(io.BytesIO(r.content))
        tmp = part.with_suffix(".tmp")
        pq.write_table(table, tmp)
        tmp.rename(part)  # atomic: a half-written page never looks finished
        rows += table.num_rows
    if rows != n:
        # The dataset was refreshed mid-download or a page came back short. Leave
        # no _SUCCESS so the next run retries; delete parts to restart cleanly.
        log.error("%s: expected %d rows, got %d. Delete the folder and rerun.", out_dir, n, rows)
        return rows
    done.write_text(json.dumps({"rows": rows, "filter": flt, "finished": time.time()}))
    return rows


def download_nfip(cfg, states: list[str], years: list[int], only: set[str]) -> None:
    d = cfg["download"]
    jobs = []
    for name, (ver, entity, state_field, year_filter, fields) in DATASETS.items():
        if only and name not in only:
            continue
        url = f"{API}/{ver}/{entity}"
        for st in states:
            for y in years:
                flt = f"{state_field} eq '{st}' and {year_filter(y)}"
                out = cfg.raw_dir / "openfema" / name / f"state={st}" / f"year={y}"
                jobs.append((name, st, y, out, url, flt, fields))
    # Biggest states first so the long jobs start early.
    jobs.sort(key=lambda j: j[1] not in {"FL", "TX", "LA", "NJ", "NY", "SC", "NC"})
    log.info("%d partitions to check", len(jobs))
    total = 0
    with ThreadPoolExecutor(max_workers=d["max_workers"]) as ex:
        futs = {ex.submit(download_partition, out, url, flt, fields, "id", d["page_size"],
                          d["timeout_s"], d["max_retries"]): (name, st, y)
                for name, st, y, out, url, flt, fields in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            name, st, y = futs[f]
            try:
                rows = f.result()
                total += rows
                log.info("[%d/%d] %s %s %d: %s rows", i, len(jobs), name, st, y, f"{rows:,}")
            except Exception as e:  # keep going; rerun picks it up
                log.error("[%d/%d] %s %s %d FAILED: %s", i, len(jobs), name, st, y, e)
    log.info("done: %s rows across finished partitions", f"{total:,}")


def download_declarations(cfg) -> None:
    d = cfg["download"]
    out = cfg.raw_dir / "openfema" / "declarations"
    rows = download_partition(out, f"{API}/v2/DisasterDeclarationsSummaries", None,
                              DECLARATION_FIELDS, "id", d["page_size"], d["timeout_s"],
                              d["max_retries"])
    log.info("declarations: %s rows", f"{rows:,}")


def download_floodsmart(cfg) -> None:
    """Grab every .xlsx linked from the FloodSmart flood insurance data page."""
    out = cfg.raw_dir / "floodsmart"
    out.mkdir(parents=True, exist_ok=True)
    html = _get(FLOODSMART_PAGE, {}, 60, 3).text
    links = sorted(set(re.findall(r'href="([^"]+?\.xlsx)"', html)))
    for link in links:
        url = link if link.startswith("http") else "https://agents.floodsmart.gov" + link
        dest = out / Path(url).name
        if dest.exists():
            continue
        r = _get(url, {}, 120, 3)
        dest.write_bytes(r.content)
        log.info("floodsmart: %s", dest.name)
    log.info("floodsmart: %d files linked", len(links))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--states", nargs="+", help="override config, e.g. NC SC")
    ap.add_argument("--years", nargs=2, type=int, metavar=("FROM", "TO"))
    ap.add_argument("--only", nargs="+", choices=["claims", "policies", "declarations", "floodsmart"])
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(a.config)
    d = cfg["download"]
    states = a.states or (STATES if d["states"] == "all" else d["states"])
    states = [s.upper() for s in states]
    lo, hi = a.years or d["years"]
    years = list(range(lo, hi + 1))
    only = set(a.only or [])

    if not only or {"claims", "policies"} & only:
        download_nfip(cfg, states, years, only & {"claims", "policies"})
    if not only or "declarations" in only:
        download_declarations(cfg)
    if not only or "floodsmart" in only:
        try:
            download_floodsmart(cfg)
        except Exception as e:
            log.warning("floodsmart download failed (optional): %s", e)


if __name__ == "__main__":
    main()

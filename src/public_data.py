"""Download traceable public observations for descriptive NC heat-health analysis.

These datasets are deliberately not coerced into the age-65+/JJA ML schema.
Use ``python -m src.public_data`` to refresh the public snapshots.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .ingest import _session, normalize_id

ARCGIS = "https://services.arcgis.com/iFBq2AW9XO0jYYF7/arcgis/rest/services/"
HRI_URL = ARCGIS + "HRI_ED3/FeatureServer/123"
HEAT_URL = ARCGIS + "main_ExtremeHeatDay3/FeatureServer/9"
CONDITIONS_URL = ARCGIS + "main_Asthma_CKD_Diabetes_COPD/FeatureServer/33"
SVI_URL = "https://svi2.cdc.gov/webapi/Documents/download"
CDC_SENIOR_URL = "https://ephtracking.cdc.gov/apigateway/api/v1/getCoreHolder/439/3/1/37/1/2023/0/0?AgeBandId=5"
LOG = logging.getLogger(__name__)


def checked_json(session: requests.Session, url: str, params: dict | None = None) -> dict:
    """Reject API errors carried in HTTP-200 responses as well as HTTP errors."""
    response = session.get(url, params=params, timeout=90)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("error") or payload.get("status") in {"Gone", "Too Many Requests"}:
        raise ValueError(f"Public data service rejected the request: {url.split('?')[0]}")
    return payload


def arcgis_rows(session: requests.Session, url: str, *, where: str = "1=1",
                 fields: str = "*", page_size: int = 1000) -> tuple[pd.DataFrame, dict]:
    """Page a public feature service, verifying row counts and unique object IDs."""
    metadata = checked_json(session, url, {"f": "json"})
    oid = next(field["name"] for field in metadata["fields"] if field["type"] == "esriFieldTypeOID")
    if fields != "*" and oid not in fields.split(","):
        fields = oid + "," + fields
    count = checked_json(session, url + "/query", {"f": "json", "where": where, "returnCountOnly": "true"})["count"]
    rows: list[dict] = []
    while len(rows) < count:
        payload = checked_json(session, url + "/query", {
            "f": "json", "where": where, "outFields": fields, "returnGeometry": "false",
            "orderByFields": oid, "resultOffset": len(rows), "resultRecordCount": page_size})
        chunk = [feature["attributes"] for feature in payload.get("features", [])]
        if not chunk:
            raise ValueError("ArcGIS returned an incomplete page sequence.")
        rows.extend(chunk)
    frame = pd.DataFrame(rows)
    if len(frame) != count or (count and frame[oid].duplicated().any()):
        raise ValueError("ArcGIS dataset changed during download or paging repeated rows.")
    return frame, metadata


def clean_measure_values(values: pd.Series) -> pd.Series:
    """Retain missing/suppressed/negative codes as unknown rather than zero."""
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.where(numeric.ge(0) & numeric.lt(float("inf")))


def normalize_hri(raw: pd.DataFrame) -> pd.DataFrame:
    """Reshape county annual ED counts/rates, preserving source measure labels."""
    frame = raw.copy()
    expected = {"hri_hosp_count", "hri_hosp_rate"}
    if set(frame.measurevar_id) != expected:
        raise ValueError("Unexpected HRI measures: verify source schema before analysis.")
    rate_labels = frame.loc[frame.measurevar_id == "hri_hosp_rate", "measure4"]
    if not rate_labels.str.contains("100,000", regex=False).all():
        raise ValueError("Source rate units changed; do not assume per 100,000.")
    frame["county_fips"] = "37" + normalize_id(frame.FIPS, 3)
    frame["value_clean"] = clean_measure_values(frame.Value)
    keys = ["county_fips", "County", "Year"]
    if frame.duplicated([*keys, "measurevar_id"]).any():
        raise ValueError("Duplicate county/year/measure in HRI source.")
    wide = frame.pivot(index=keys, columns="measurevar_id", values="value_clean").reset_index()
    wide.columns.name = None
    wide = wide.rename(columns={"County": "county", "Year": "year", "hri_hosp_count": "ed_visits_all_ages",
                                "hri_hosp_rate": "ed_rate_all_ages_per_100k"})
    wide["age_group"] = "all ages / no age stratification in source"
    wide["period"] = "annual; monthly/seasonal subset unavailable in this layer"
    wide["source_measure_id_count"] = "hri_hosp_count"
    wide["source_measure_id_rate"] = "hri_hosp_rate"
    return wide


def normalize_svi(raw: pd.DataFrame, width: int) -> pd.DataFrame:
    """Keep useful SVI observations with explicit denominators and vintage."""
    fields = {"E_TOTPOP": "population", "E_AGE65": "senior_population", "EP_AGE65": "pct_seniors",
              "EP_POV150": "pct_population_below_150pct_poverty", "EP_DISABL": "pct_civilian_noninstitutionalized_disabled",
              "EP_NOVEH": "pct_households_without_vehicle", "RPL_THEMES": "svi_state_percentile"}
    result = raw[["FIPS", "COUNTY", *fields]].copy()
    result["FIPS"] = normalize_id(result.FIPS, width)
    result = result.rename(columns={"FIPS": "county_fips" if width == 5 else "GEOID", "COUNTY": "county", **fields})
    for col in fields.values():
        result[col] = clean_measure_values(result[col])
    result["acs_period"] = "2018-2022"
    result["svi_year"] = 2022
    if width == 11:
        result["county_fips"] = result.GEOID.str[:5]
    return result


def extract_cdc_senior(payload: dict) -> pd.DataFrame:
    """Validate age labels, year, geography, and suppression in a CDC response."""
    rows = []
    for record in payload.get("tableResult", []):
        strata = payload.get("lookupList", {}).get(str(record["groupById"]), [])
        age = next((item["itemName"] for item in strata if item.get("columnName") == "AgeBandId"), None)
        if record["geoId"] != "37" or str(record["temporal"]) != "2023" or age != ">= 65":
            raise ValueError("CDC snapshot does not match NC/2023/65+.")
        value = pd.to_numeric(record["dataValue"], errors="coerce")
        if str(record.get("suppressionFlag")) != "0" or value < 0:
            value = float("nan")
        rows.append({"state_fips": "37", "state": "North Carolina", "year": 2023, "age_group": "65+",
                     "ed_rate_per_100k_seniors": value, "period": "annual", "measure_id": 439,
                     "source_url": CDC_SENIOR_URL})
    if len(rows) != 1:
        raise ValueError("Expected exactly one published NC senior rate in the snapshot.")
    return pd.DataFrame(rows)


def download_public_data(output: Path = Path("data/public"), raw_dir: Path = Path("data/raw/public")) -> dict:
    """Fetch public datasets, retain source metadata, and record snapshot hashes."""
    output.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    source_dir = output / "metadata"
    source_dir.mkdir(exist_ok=True)
    retrieved = datetime.now(timezone.utc).isoformat()
    manifest: dict[str, Any] = {"retrieved_at": retrieved, "sources": []}

    def save(name: str, frame: pd.DataFrame, url: str, description: str, **details: Any) -> None:
        path = output / (name + ".csv")
        frame.to_csv(path, index=False)
        manifest["sources"].append({"file": path.name, "url": url, "description": description,
            "rows": len(frame), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **details})

    with _session() as session:
        common = "Year,County,measurevar_id,measure4,Value"
        LOG.info("Downloading county HRI outcomes")
        hri, metadata = arcgis_rows(session, HRI_URL, fields=common + ",FIPS")
        hri.to_csv(raw_dir / "hri_source.csv", index=False)
        (source_dir / "hri_schema.json").write_text(json.dumps(metadata, indent=2))
        save("nc_county_heat_ed_2016_2023", normalize_hri(hri), HRI_URL,
             "NC Climate Impact Compendium county annual all-age heat-related ED counts and crude rates",
             age_specific=False, rate_per=100000, source_unit_conflict="StoryMap prose says per 10,000; layer measure labels say per 100,000. Layer labels are retained; count/population consistency is audited in the analysis report.")

        LOG.info("Downloading tract heat exposure, 2016–2023")
        heat, metadata = arcgis_rows(session, HEAT_URL, where="Year >= 2016 AND Year <= 2023",
                                    fields=common + ",STATEFP,COUNTYFP,TRACTCE")
        heat.to_csv(raw_dir / "heat_source.csv", index=False)
        (source_dir / "heat_schema.json").write_text(json.dumps(metadata, indent=2))
        heat["GEOID"] = normalize_id(heat.STATEFP, 2) + normalize_id(heat.COUNTYFP, 3) + normalize_id(heat.TRACTCE, 6)
        heat["county_fips"] = heat.GEOID.str[:5]
        heat["extreme_heat_days"] = clean_measure_values(heat.Value)
        heat = heat.rename(columns={"Year": "year", "County": "county"})
        if heat.duplicated(["GEOID", "year"]).any():
            raise ValueError("Duplicate tract/year in heat exposure layer.")
        save("nc_tract_extreme_heat_days_2016_2023", heat[["GEOID", "county_fips", "county", "year", "extreme_heat_days"]],
             HEAT_URL, "Modeled tract extreme heat days; StoryMap definition: daily maximum heat index exceeds 95°F",
             temporal_scope="Annual source values; CDC historical heat product describes May–September", not_lst=True)

        LOG.info("Downloading county underlying-condition prevalence")
        conditions, metadata = arcgis_rows(session, CONDITIONS_URL, fields="*")
        conditions.to_csv(raw_dir / "conditions_source.csv", index=False)
        (source_dir / "conditions_schema.json").write_text(json.dumps(metadata, indent=2))
        conditions["value"] = clean_measure_values(conditions.Value)
        conditions["county_fips"] = "37" + normalize_id(conditions.FIPS, 3)
        conditions = conditions.rename(columns={"County": "county", "Year": "year", "measurevar_id": "measure", "measure4": "definition"})
        save("nc_county_chronic_conditions_2018_2021", conditions[["county_fips", "county", "year", "measure", "definition", "value"]],
             CONDITIONS_URL, "NC dashboard age-adjusted adult 18+ asthma, CKD, COPD, and diabetes prevalence (%)",
             age_specific=False, modeled_prevalence=True)

        for geography, category, name, width in [("county", "states_counties", "NORTHCAROLINA_COUNTY", 5),
                                                 ("tract", "states", "NORTHCAROLINA", 11)]:
            LOG.info("Downloading CDC/ATSDR 2022 SVI %s data", geography)
            params = {"year": 2022, "type": "csv", "category": category, "name": name}
            response = session.get(SVI_URL, params=params, timeout=90)
            response.raise_for_status()
            raw = pd.read_csv(io.BytesIO(response.content), dtype={"FIPS": str})
            (raw_dir / f"svi_{geography}_2022.csv").write_bytes(response.content)
            save(f"nc_{geography}_svi_2022", normalize_svi(raw, width), response.url,
                 "CDC/ATSDR SVI 2022 state-ranked observations; ACS 2018–2022 estimates",
                 age_specific="65+ population only, not senior illness or senior poverty", original_sha256=hashlib.sha256(response.content).hexdigest())

        LOG.info("Downloading simplified county boundaries for the descriptive map")
        first_year = int(hri.Year.min())
        params = {"f": "geojson", "where": f"Year = {first_year} AND measurevar_id = 'hri_hosp_count'",
                  "outFields": "County,FIPS", "returnGeometry": "true", "outSR": 4326,
                  "maxAllowableOffset": 0.002, "resultRecordCount": 1000}
        geometry = checked_json(session, HRI_URL + "/query", params)
        if len(geometry.get("features", [])) != 100 or geometry.get("exceededTransferLimit"):
            raise ValueError("Expected all 100 NC county geometries.")
        path = output / "nc_counties_simplified.geojson"
        path.write_text(json.dumps(geometry, separators=(",", ":")))
        manifest["sources"].append({"file": path.name, "url": HRI_URL + "/query", "parameters": params,
            "description": "Public dashboard county geometry simplified to ~0.002 degrees for display only",
            "rows": 100, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    # This observed CDC response was fetched before anonymous API rate limiting.
    # Keep it reproducible offline; do not retry around server rate limits.
    senior_snapshot = source_dir / "cdc_nc_seniors_2023.json"
    if senior_snapshot.exists():
        save("nc_state_senior_heat_ed_2023", extract_cdc_senior(json.loads(senior_snapshot.read_text())),
             CDC_SENIOR_URL, "CDC Tracking measure 439: published annual age-65+ NC statewide ED rate",
             age_specific=True, geography="state", originally_retrieved_at="2026-12-28",
             original_sha256=hashlib.sha256(senior_snapshot.read_bytes()).hexdigest(),
             refresh_status="Archived observed response; automatic refresh disabled after anonymous API rate limiting")
    manifest["limitations"] = [
        "No observed tract-year age-65+ June–August outcome panel has been acquired.",
        "County HRI observations have no age/month strata and are not relabeled as senior outcomes.",
        "CDC senior observation is statewide and annual for 2023 only.",
        "SVI poverty is below 150% of poverty, all ages; not seniors below the federal poverty line.",
        "Modeled heat-index exceedances are not Landsat land-surface temperatures.",
        "NC dashboard layer rate label and StoryMap prose disagree on denominator scale; see source manifest.",
    ]
    (output / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, default=Path("data/public"))
    cli.add_argument("--raw-dir", type=Path, default=Path("data/raw/public"))
    args = cli.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download_public_data(args.output_dir, args.raw_dir)

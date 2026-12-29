"""Ingest tract boundaries, annual exposures, ACS estimates, and senior ED rates.

Real inputs must share a documented tract vintage. Missing real files never
silently trigger simulated data. Rates are summer visits per 100,000 seniors.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from shapely.geometry import box
from urllib3.util.retry import Retry

CRS = "EPSG:32119"
LOG = logging.getLogger(__name__)
DEMOGRAPHICS = ["population", "senior_population", "pct_seniors",
                "pct_seniors_living_alone", "pct_seniors_below_poverty",
                "pct_housing_pre1980"]
ENVIRONMENT = ["lst_c", "pct_impervious", "pct_tree_canopy"]


def normalize_id(values: pd.Series, width: int) -> pd.Series:
    """Preserve leading zeros while rejecting malformed geographic IDs."""
    result = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    if result.isna().any() or not result.str.fullmatch(rf"\d{{1,{width}}}").all():
        raise ValueError(f"Geographic IDs must contain at most {width} digits.")
    return result.str.zfill(width)


def validate_tracts(tracts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Validate NC polygons and return one row per tract in the analysis CRS."""
    tracts = tracts.copy()
    if tracts.crs is None:
        raise ValueError("Tract boundaries require an explicit CRS.")
    tracts["GEOID"] = normalize_id(tracts["GEOID"], 11)
    if tracts.GEOID.duplicated().any() or not tracts.GEOID.str.startswith("37").all():
        raise ValueError("Expected unique North Carolina tract GEOIDs (state 37).")
    if (tracts.geometry.isna().any() or tracts.geometry.is_empty.any()
            or not tracts.geometry.is_valid.all()
            or not tracts.geom_type.isin(["Polygon", "MultiPolygon"]).all()):
        raise ValueError("Boundaries must contain valid, nonempty polygons.")
    if "NAME" not in tracts:
        tracts["NAME"] = tracts.GEOID
    tracts["county_fips"] = tracts.GEOID.str[:5]
    return tracts[["GEOID", "NAME", "county_fips", "geometry"]].to_crs(CRS)


def fetch_nc_tracts(year: int = 2022, path: Path | None = None) -> gpd.GeoDataFrame:
    """Read local boundaries or fetch NC TIGER/Line polygons with pygris."""
    if path is not None:
        return validate_tracts(gpd.read_file(path))
    from pygris import tracts
    return validate_tracts(tracts(state="37", year=year, cb=False, cache=False))


def zonal_mean(tracts: gpd.GeoDataFrame, raster_path: Path, *, scale: float = 1.0,
               offset: float = 0.0, valid_min: float | None = None,
               valid_max: float | None = None, nodata: float | None = None) -> pd.DataFrame:
    """Warp a continuous raster to EPSG:32119 and compute valid-pixel means.

    Inputs must be cloud/QA-masked summer composites. Scale/offset apply to
    valid raw pixels; bounds apply in physical units. Nearest-neighbor warping
    preserves input values and nodata codes. No full-state array is loaded.
    """
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    from rasterio.shutil import copy as raster_copy
    from rasterstats import zonal_stats
    from tempfile import TemporaryDirectory

    if not np.isfinite([scale, offset]).all():
        raise ValueError("Raster scale and offset must be finite.")
    if valid_min is not None and valid_max is not None and valid_min > valid_max:
        raise ValueError("Raster valid_min must not exceed valid_max.")
    tracts = tracts.to_crs(CRS)
    with TemporaryDirectory(prefix="nc-heat-raster-") as tmp:
        warped_path = Path(tmp) / "projected.tif"
        with rasterio.open(raster_path) as source:
            if source.crs is None:
                raise ValueError(f"Raster has no CRS: {raster_path}")
            options: dict[str, Any] = dict(crs=CRS, dtype="float32", nodata=np.nan,
                                           resampling=Resampling.nearest)
            if nodata is not None:
                options["src_nodata"] = nodata
            with WarpedVRT(source, **options) as vrt:
                raster_copy(vrt, warped_path, driver="GTiff", tiled=True, compress="DEFLATE")
        with rasterio.open(warped_path, "r+") as dataset:
            for _, window in dataset.block_windows(1):
                values = dataset.read(1, window=window, masked=True).filled(np.nan)
                values = values * scale + offset
                values[~np.isfinite(values)] = np.nan
                if valid_min is not None:
                    values[values < valid_min] = np.nan
                if valid_max is not None:
                    values[values > valid_max] = np.nan
                dataset.write(values.astype("float32"), 1, window=window)
        stats = zonal_stats(tracts.geometry, str(warped_path), stats=["mean", "count"],
                            nodata=np.nan, all_touched=False)
    return pd.DataFrame(stats, index=tracts.index)


def _session() -> requests.Session:
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    return session


def _get_json(session: requests.Session, url: str, params: dict | None = None) -> Any:
    try:
        response = session.get(url, params=params, timeout=90)
        response.raise_for_status()
    except requests.RequestException:
        # Request exceptions contain URLs, which may include a private API key.
        raise ValueError("Census API request failed; check connectivity, credentials, and dataset year.") from None
    try:
        return response.json()
    except ValueError:
        if "missing key" in response.text.lower():
            raise ValueError("Census API requires a key. Set CENSUS_API_KEY or supply local demographics_csv files.") from None
        raise ValueError("Census API did not return JSON; check the year/API key.") from None


def acs_variable_groups(housing_metadata: dict) -> dict[str, list[str]]:
    """Use labels for housing bins, whose numbering changes across vintages."""
    old_housing = []
    for code, info in housing_metadata["variables"].items():
        if re.fullmatch(r"B25034_\d{3}E", code):
            label = info.get("label", "").split("!!")[-1]
            years = [int(y) for y in re.findall(r"\b(?:18|19|20)\d{2}\b", label)]
            if "Built" in label and years and max(years) < 1980:
                old_housing.append(code)
    if len(old_housing) != 5:
        raise ValueError("Unexpected B25034 housing bins; inspect Census metadata.")
    return {
        "population": ["B01001_001E"],
        "senior_population": [f"B01001_{i:03d}E" for i in [20, 21, 22, 23, 24, 25, 44, 45, 46, 47, 48, 49]],
        "seniors_alone": ["B09020_015E", "B09020_018E"],
        "alone_universe": ["B09020_001E"],
        "seniors_poor": [f"B17001_{i:03d}E" for i in [15, 16, 29, 30]],
        "poverty_universe": [f"B17001_{i:03d}E" for i in [15, 16, 29, 30, 44, 45, 58, 59]],
        "old_housing": sorted(old_housing),
        "housing_units": ["B25034_001E"],
    }


def demographics_from_counts(counts: pd.DataFrame) -> pd.DataFrame:
    """Calculate percentages using each ACS table's appropriate universe."""
    frame = counts.copy()
    for target, numerator, denominator in [
        ("pct_seniors", "senior_population", "population"),
        ("pct_seniors_living_alone", "seniors_alone", "alone_universe"),
        ("pct_seniors_below_poverty", "seniors_poor", "poverty_universe"),
        ("pct_housing_pre1980", "old_housing", "housing_units"),
    ]:
        frame[target] = 100 * frame[numerator] / frame[denominator].where(frame[denominator] > 0)
    return frame[["GEOID", *DEMOGRAPHICS]]


def harmonize_acs_counts(counts: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Allocate ACS counts to fixed-vintage tracts before calculating ratios.

    Crosswalk columns: source_geoid, GEOID, weight. Weights sum to one for each
    source tract. Population-weighted relationships are preferred; using one
    allocation for housing and people is an approximation documented by users.
    """
    crosswalk = crosswalk.copy()
    crosswalk["source_geoid"] = normalize_id(crosswalk.source_geoid, 11)
    crosswalk["GEOID"] = normalize_id(crosswalk.GEOID, 11)
    crosswalk["weight"] = pd.to_numeric(crosswalk.weight, errors="raise")
    if crosswalk.duplicated(["source_geoid", "GEOID"]).any():
        raise ValueError("Duplicate ACS crosswalk links.")
    totals = crosswalk.groupby("source_geoid").weight.sum()
    if (not np.isfinite(crosswalk.weight).all() or (crosswalk.weight < 0).any()
            or not np.allclose(totals, 1, atol=1e-5)
            or set(counts.GEOID) != set(totals.index)):
        raise ValueError("ACS crosswalk must completely cover source tracts with weights summing to one.")
    columns = counts.columns.difference(["GEOID"]).tolist()
    links = crosswalk[crosswalk.weight > 0].merge(counts.rename(columns={"GEOID": "source_geoid"}),
                            on="source_geoid", validate="many_to_one")
    links[columns] = links[columns].mul(links.weight, axis=0)
    # A suppressed component makes the receiving total unknown, not zero.
    return links.groupby("GEOID")[columns].agg(lambda x: x.sum(skipna=False)).reset_index()


def fetch_acs(year: int, cache_dir: Path, crosswalk_path: Path | None = None) -> pd.DataFrame:
    """Fetch NC ACS 5-year counts in API-safe batches and cache raw estimates."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"acs_counts_{year}.csv"
    if cache.exists():
        counts = pd.read_csv(cache, dtype={"GEOID": str})
    else:
        base = f"https://api.census.gov/data/{year}/acs/acs5"
        with _session() as session:
            groups = acs_variable_groups(_get_json(session, base + "/groups/B25034.json"))
            variables = sorted({v for group in groups.values() for v in group})
            chunks = []
            for start in range(0, len(variables), 45):
                params = {"get": ",".join(variables[start:start + 45]), "for": "tract:*", "in": "state:37"}
                if os.getenv("CENSUS_API_KEY"):
                    params["key"] = os.environ["CENSUS_API_KEY"]
                payload = _get_json(session, base, params)
                chunk = pd.DataFrame(payload[1:], columns=payload[0])
                chunk["GEOID"] = chunk.state + chunk.county + chunk.tract
                chunks.append(chunk.drop(columns=["state", "county", "tract"]).set_index("GEOID"))
        raw = pd.concat(chunks, axis=1).apply(pd.to_numeric, errors="coerce")
        raw = raw.mask(raw < 0)  # Census suppression/missing sentinel values.
        counts = pd.DataFrame({name: raw[codes].sum(axis=1, min_count=len(codes))
                               for name, codes in groups.items()}).reset_index()
        counts.to_csv(cache, index=False)
    if crosswalk_path is not None:
        counts = harmonize_acs_counts(counts, pd.read_csv(crosswalk_path, dtype=str))
    return demographics_from_counts(counts)


def load_health(path: Path, geography: str) -> pd.DataFrame:
    """Read already-filtered June–August, age-65+ outcomes; retain suppression.

    CSV: year, geographic ID, and ed_rate OR ed_visits + senior_population.
    Rates are crude visits per 100,000 seniors, not age-adjusted or all-age rates.
    """
    keys = {"tract": ("GEOID", 11), "county": ("county_fips", 5), "zip": ("ZIP", 5)}
    if geography not in keys:
        raise ValueError("Health geography must be tract, county, or zip.")
    key, width = keys[geography]
    frame = pd.read_csv(path, dtype=str)
    frame[key] = normalize_id(frame[key], width)
    numeric_year = pd.to_numeric(frame.year, errors="raise")
    if not np.isfinite(numeric_year).all() or (numeric_year % 1 != 0).any():
        raise ValueError("Health years must be integers.")
    frame["year"] = numeric_year.astype(int)
    if frame.duplicated([key, "year"]).any():
        raise ValueError("Health CSV must have one summer outcome per geography/year.")
    for column in ["ed_rate", "ed_visits", "senior_population"]:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = frame[column].where(np.isfinite(frame[column]) & (frame[column] >= 0))
    if "ed_rate" not in frame:
        frame["ed_rate"] = 100_000 * frame.ed_visits / frame.senior_population.where(frame.senior_population > 0)
    return frame


def align_health(panel: pd.DataFrame, health: pd.DataFrame, geography: str,
                 crosswalk: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join tract/county rates or allocate ZIP numerators AND denominators.

    HUD ZIP-to-tract RES_RATIO has ZIP totals in its denominator. It must not
    be used directly to average ZIP rates. Residential addresses only proxy
    senior population. Suppressed ZIP contributors suppress the tract target.
    """
    if geography in {"tract", "county"}:
        key = "GEOID" if geography == "tract" else "county_fips"
        result = panel.merge(health[[key, "year", "ed_rate"]], on=[key, "year"],
                             how="left", validate="many_to_one")
    elif geography == "zip":
        if crosswalk is None or "senior_population" not in health:
            raise ValueError("ZIP allocation needs a HUD ZIP-tract crosswalk and source senior_population.")
        crosswalk = crosswalk.copy().rename(columns={"TRACT": "GEOID"})
        crosswalk["ZIP"] = normalize_id(crosswalk.ZIP, 5)
        crosswalk["GEOID"] = normalize_id(crosswalk.GEOID, 11)
        crosswalk["RES_RATIO"] = pd.to_numeric(crosswalk.RES_RATIO, errors="raise")
        keys = ["ZIP"]
        if "year" in crosswalk:
            crosswalk["year"] = pd.to_numeric(crosswalk.year, errors="raise").astype(int)
            keys.append("year")
        if crosswalk.duplicated([*keys, "GEOID"]).any():
            raise ValueError("Duplicate ZIP-tract crosswalk links.")
        totals = crosswalk.groupby(keys).RES_RATIO.sum()
        if (not np.isfinite(crosswalk.RES_RATIO).all() or (crosswalk.RES_RATIO < 0).any()
                or not np.allclose(totals, 1, atol=0.001)):
            raise ValueError("Provide complete ZIP-to-tract RES_RATIO weights (sum one per ZIP/year).")
        # Start from links so missing source outcomes propagate as missing.
        if "year" not in crosswalk:
            crosswalk = crosswalk.merge(pd.DataFrame({"year": sorted(panel.year.unique())}), how="cross")
        links = crosswalk[crosswalk.RES_RATIO > 0].merge(
            health[["ZIP", "year", "ed_rate", "senior_population"]],
            on=["ZIP", "year"], how="left", validate="many_to_one")
        links["exposure"] = links.senior_population * links.RES_RATIO
        links["visits"] = links.ed_rate * links.exposure / 100_000
        links["invalid"] = links.ed_rate.isna() | links.exposure.isna() | (links.exposure <= 0)
        totals = links.groupby(["GEOID", "year"]).agg(
            visits=("visits", "sum"), exposure=("exposure", "sum"), invalid=("invalid", "any"))
        totals["ed_rate"] = (100_000 * totals.visits / totals.exposure).mask(totals.invalid)
        result = panel.merge(totals[["ed_rate"]].reset_index(), on=["GEOID", "year"],
                             how="left", validate="one_to_one")
    else:
        raise ValueError(f"Unknown health geography: {geography}")
    result["target_geography"] = geography
    result["target_is_proxy"] = geography != "tract"
    return result


def generate_simulated_data(n_tracts: int = 160, years: range = range(2018, 2025),
                            seed: int = 42) -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict]:
    """Generate fictional polygons and repeated annual data, entirely offline."""
    if n_tracts < 10 or len(years) < 4:
        raise ValueError("Simulated mode needs at least 10 tracts and four years.")
    rng = np.random.default_rng(seed)
    width = int(np.ceil(np.sqrt(n_tracts * 1.6)))
    cells = np.arange(n_tracts)
    x, y = cells % width, cells // width
    tracts = validate_tracts(gpd.GeoDataFrame({
        "GEOID": [f"37001{i + 1:06d}" for i in cells],
        "NAME": [f"Simulated tract {i + 1:03d}" for i in cells],
    }, geometry=[box(470000 + a * 6000, 180000 + b * 6000,
                     476000 + a * 6000, 186000 + b * 6000) for a, b in zip(x, y)], crs=CRS))
    urban = rng.beta(2, 2, n_tracts)
    poverty = rng.uniform(3, 35, n_tracts)
    senior_pct = rng.uniform(10, 38, n_tracts)
    population = rng.integers(1800, 6500, n_tracts).astype(float)
    population[0] = 0
    alone = rng.uniform(15, 48, n_tracts)
    housing = rng.uniform(10, 85, n_tracts)
    frames = []
    for year in years:
        frame = tracts.drop(columns="geometry").copy()
        frame["year"] = year
        frame["population"] = population * (1 + 0.008 * (year - years[0]))
        frame["pct_seniors"] = senior_pct + 0.1 * (year - years[0])
        frame["senior_population"] = frame.population * frame.pct_seniors / 100
        frame["pct_seniors_living_alone"] = alone + rng.normal(0, 1, n_tracts)
        frame["pct_seniors_below_poverty"] = np.clip(poverty + rng.normal(0, 1, n_tracts), 0, 100)
        frame["pct_housing_pre1980"] = housing
        frame["pct_impervious"] = 7 + 80 * urban
        frame["pct_tree_canopy"] = np.clip(85 - 65 * urban + rng.normal(0, 5, n_tracts), 0, 100)
        frame["lst_c"] = 28 + 11 * urban + 0.18 * (year - years[0]) + rng.normal(0, 1.4, n_tracts)
        heat = np.maximum(frame.lst_c.to_numpy() - 31, 0)
        frame["ed_rate"] = np.maximum(0, 35 + 4 * heat ** 2
            + 1.7 * frame.pct_seniors_below_poverty + 0.7 * alone
            + 0.45 * heat * frame.pct_seniors_below_poverty
            + 12 * np.sin(x / 3) + rng.normal(0, 14, n_tracts))
        frame["target_geography"] = "tract"
        frame["target_is_proxy"] = False
        frame["data_source"] = "simulated"
        # Missing predictors exercise fold-local imputation. Never impute labels.
        for column in [*ENVIRONMENT, *DEMOGRAPHICS[2:]]:
            frame.loc[rng.random(n_tracts) < 0.025, column] = np.nan
        frames.append(frame)
    return tracts, pd.concat(frames, ignore_index=True), {
        "mode": "simulated", "seed": seed, "boundary_vintage": "fictional",
        "target_units": "simulated summer ED visits per 100,000 seniors",
        "validation_scope": "Software demonstration only; no real health-risk validation.",
        "prediction_timing": "Retrospective summer exposure model, not a preseason forecast.",
    }


def load_real_data(config_path: Path) -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict]:
    """Build a fixed-geography annual panel from a JSON manifest (see example)."""
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text())
    root = config_path.parent

    def resolve(value: str) -> Path:
        return (root / value).resolve()

    health_config = config["health"]
    if (health_config.get("age_group") != "65+" or health_config.get("season") != "JJA"
            or health_config.get("rate_per") != 100000):
        raise ValueError("Manifest must attest health age_group=65+, season=JJA, rate_per=100000.")
    boundary_year = int(config["boundary_year"])
    tracts = fetch_nc_tracts(boundary_year, resolve(config["tracts_path"]) if config.get("tracts_path") else None)
    cache = resolve(config.get("cache_dir", "../.cache/census"))
    frames = []
    for year_text, inputs in sorted(config["years"].items()):
        year = int(year_text)
        LOG.info("Loading real features for %s", year)
        acs_year = int(inputs["acs_year"])
        if acs_year > year - 2:
            raise ValueError(f"ACS {acs_year} was not available before summer {year}; use year-2 or older.")
        if inputs.get("demographics_csv"):
            demographics = pd.read_csv(resolve(inputs["demographics_csv"]), dtype={"GEOID": str})
        else:
            if (acs_year < 2020) != (boundary_year < 2020) and not inputs.get("acs_crosswalk_csv"):
                raise ValueError("2010/2020 tract vintages differ: provide acs_crosswalk_csv or harmonized demographics_csv.")
            demographics = fetch_acs(acs_year, cache, resolve(inputs["acs_crosswalk_csv"])
                                     if inputs.get("acs_crosswalk_csv") else None)
        demographics["GEOID"] = normalize_id(demographics.GEOID, 11)
        if demographics.GEOID.duplicated().any() or set(demographics.GEOID) != set(tracts.GEOID):
            raise ValueError(f"ACS {acs_year} coverage differs from fixed tract boundaries; harmonize vintages first.")
        frame = tracts.drop(columns="geometry").merge(demographics[["GEOID", *DEMOGRAPHICS]],
                                                      on="GEOID", validate="one_to_one")
        frame["year"] = year
        frame["acs_year"] = acs_year
        for feature in ENVIRONMENT:
            spec = inputs[feature]
            options = {k: spec[k] for k in ["scale", "offset", "valid_min", "valid_max", "nodata"] if k in spec}
            if feature.startswith("pct_"):
                options.setdefault("valid_min", 0)
                options.setdefault("valid_max", 100)
            if int(spec["source_year"]) > year:
                raise ValueError(f"Future {feature} raster would leak information into {year}.")
            stats = zonal_mean(tracts, resolve(spec["path"]), **options)
            frame[feature] = stats["mean"].to_numpy()
            frame[f"{feature}_pixel_count"] = stats["count"].to_numpy()
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    health = load_health(resolve(health_config["path"]), health_config["geography"])
    crosswalk = pd.read_csv(resolve(health_config["crosswalk_path"]), dtype=str) if health_config.get("crosswalk_path") else None
    if health_config["geography"] == "tract" and not set(health.GEOID).issubset(set(tracts.GEOID)):
        raise ValueError("Health tract IDs differ from the analysis grid; harmonize health geography first.")
    if crosswalk is not None:
        crosswalk_ids = normalize_id(crosswalk["TRACT"] if "TRACT" in crosswalk else crosswalk["GEOID"], 11)
        nc_ids = set(crosswalk_ids[crosswalk_ids.str.startswith("37")])
        if not nc_ids.issubset(set(tracts.GEOID)):
            raise ValueError("HUD crosswalk NC tract vintage differs from the analysis grid.")
    panel = align_health(panel, health, health_config["geography"], crosswalk)
    panel["data_source"] = "observed"
    metadata = {"mode": "real", "boundary_vintage": boundary_year,
                "manifest": config, "target_units": "summer ED visits per 100,000 seniors",
                "prediction_timing": "Retrospective summer exposure model, not a preseason forecast.",
                "validation_scope": "Temporal validation on observed tract outcomes." if health_config["geography"] == "tract"
                else "Descriptive validation against interpolated targets; NOT observed tract-level validation."}
    return tracts, panel, metadata

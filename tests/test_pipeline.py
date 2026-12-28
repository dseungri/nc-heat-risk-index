"""Numerical, leakage, and end-to-end regression checks; no network required."""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from main import main
from src.ingest import (CRS, DEMOGRAPHICS, acs_variable_groups, align_health,
                        demographics_from_counts, generate_synthetic_data,
                        harmonize_acs_counts, load_health, load_real_data, fetch_acs, _get_json,
                        normalize_id, zonal_mean)
from src.index_and_map import INDEX, assign_tiers, make_risk_index
from src.preprocess import FEATURES, make_preprocessor, prepare_panel
from src.train import predict_rates, residual_morans_i, temporal_folds, train_models


@pytest.fixture(scope="module")
def fitted():
    tracts, raw, _ = generate_synthetic_data(32)
    panel, _ = prepare_panel(raw)
    result = train_models(panel, tracts, quick=True, permutations=19)
    return tracts, panel, result


def test_year_blocks_and_holdout_selection(fitted):
    _, panel, result = fitted
    years = panel.loc[panel.year <= 2022, "year"]
    for training, validation in temporal_folds(years):
        assert years.iloc[training].max() < years.iloc[validation].min()
        assert len(years.iloc[validation].unique()) == 1
    assert result.train.year.max() == 2022
    assert set(result.test_predictions.year) == {2023, 2024}
    cv = {name: info["cv_rmse"] for name, info in result.report["models"].items()}
    assert result.model_name == min(cv, key=cv.get)


def test_test_labels_cannot_change_model(fitted):
    tracts, panel, original = fitted
    changed = panel.copy()
    changed.loc[changed.year >= 2023, "ed_rate"] += 10_000
    altered = train_models(changed, tracts, quick=True, permutations=19)
    assert altered.model_name == original.model_name
    np.testing.assert_allclose(predict_rates(altered.model, panel), predict_rates(original.model, panel))


def test_preprocessing_is_fit_only_on_training():
    train = pd.DataFrame({"feature": [1.0, 3.0, np.nan]})
    pre = make_preprocessor("standard").fit(train)
    assert pre.named_steps["imputer"].statistics_[0] == 2
    pre.transform(pd.DataFrame({"feature": [100_000.0, np.nan]}))
    assert pre.named_steps["scaler"].mean_[0] == 2


def test_missing_outcomes_never_imputed_and_zero_population_dropped():
    _, panel, _ = generate_synthetic_data(20)
    panel.loc[1, "ed_rate"] = np.nan
    panel.loc[2, "pct_seniors_below_poverty"] = -666666666
    panel.loc[3, "pct_tree_canopy"] = 255
    clean, quality = prepare_panel(panel)
    assert quality["excluded_zero_population_rows"] == 7
    assert clean.ed_rate.isna().sum() == 1
    assert clean.loc[clean.GEOID == panel.loc[2, "GEOID"], "pct_seniors_below_poverty"].isna().any()
    assert clean.loc[clean.GEOID == panel.loc[3, "GEOID"], "pct_tree_canopy"].isna().any()


def test_synthetic_reproducibility_and_duplicates():
    _, a, _ = generate_synthetic_data(16)
    _, b, _ = generate_synthetic_data(16)
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(ValueError, match="one record"):
        prepare_panel(pd.concat([a, a.iloc[:1]]))


def test_index_is_bounded_ranked_and_training_calibrated(fitted):
    _, panel, result = fitted
    latest = panel[panel.year == 2024]
    scored, calibration, bundle = make_risk_index(latest, result)
    assert scored[INDEX].between(0, 100).all()
    assert scored.predicted_ed_rate.is_monotonic_decreasing
    assert (scored.risk_tier == "Critical").sum() == 4
    assert calibration["minimum_rate"] == pytest.approx(predict_rates(result.model, result.train).min())
    assert bundle["feature_minmax_preprocessor"].transform(latest[FEATURES]).min() >= 0
    altered = latest.copy()
    altered["ed_rate"] = 1e9
    scored2, _, _ = make_risk_index(altered, result)
    np.testing.assert_allclose(scored[INDEX], scored2[INDEX])


def test_equal_scores_do_not_manufacture_critical_risk():
    rows = pd.DataFrame({"GEOID": ["2", "1"], "predicted_ed_rate": [4.0, 4.0]})
    assert set(assign_tiers(rows).risk_tier) == {"Moderate"}


def test_count_denominators_and_suppression():
    counts = pd.DataFrame({"GEOID": ["37001000100"], "population": [1000], "senior_population": [200],
        "seniors_alone": [40], "alone_universe": [200], "seniors_poor": [30], "poverty_universe": [150],
        "old_housing": [50], "housing_units": [250]})
    demographics = demographics_from_counts(counts)
    assert demographics.loc[0, "pct_seniors"] == 20
    assert demographics.loc[0, "pct_seniors_below_poverty"] == 20
    counts.loc[0, "poverty_universe"] = 0
    assert pd.isna(demographics_from_counts(counts).loc[0, "pct_seniors_below_poverty"])


def test_housing_bins_use_labels_not_fixed_numbers():
    metadata = {"variables": {f"B25034_{i:03d}E": {"label": f"Estimate!!Total:!!Built {label}"}
        for i, label in enumerate(["2020 or later", "1980 to 1989", "1970 to 1979", "1960 to 1969",
                                   "1950 to 1959", "1940 to 1949", "1939 or earlier"], 2)}}
    groups = acs_variable_groups(metadata)
    assert groups["old_housing"] == [f"B25034_{i:03d}E" for i in range(4, 9)]


def test_acs_request_aggregation_and_cache(tmp_path, monkeypatch):
    metadata = {"variables": {f"B25034_{i:03d}E": {"label": f"Estimate!!Total:!!Built {label}"}
        for i, label in enumerate(["1970 to 1979", "1960 to 1969", "1950 to 1959",
                                   "1940 to 1949", "1939 or earlier"], 7)}}

    def fake_json(session, url, params=None):
        if url.endswith(".json"):
            return metadata
        variables = params["get"].split(",")
        assert len(variables) <= 45
        assert params["in"] == "state:37"
        values = [{"B01001_001E": "1000", "B09020_001E": "120", "B25034_001E": "200"}.get(v, "10") for v in variables]
        suppressed = values.copy()
        suppressed[variables.index("B17001_015E")] = "-666666666"
        return [[*variables, "state", "county", "tract"], [*values, "37", "001", "000100"],
                [*suppressed, "37", "001", "000200"]]

    monkeypatch.setattr("src.ingest._get_json", fake_json)
    frame = fetch_acs(2022, tmp_path)
    assert frame.loc[0, "pct_seniors"] == 12
    assert frame.loc[0, "pct_seniors_below_poverty"] == 50
    assert frame.loc[0, "pct_housing_pre1980"] == 25
    assert pd.isna(frame.loc[1, "pct_seniors_below_poverty"])
    monkeypatch.setattr("src.ingest._get_json", lambda *a: pytest.fail("Cache should avoid network calls"))
    pd.testing.assert_frame_equal(fetch_acs(2022, tmp_path), frame, check_dtype=False)


def test_census_missing_key_error_is_actionable():
    class Response:
        text = "<title>Missing Key</title>"

        def raise_for_status(self):
            pass

        def json(self):
            raise ValueError("Invalid JSON")

    class Session:
        def get(self, *args, **kwargs):
            return Response()

    with pytest.raises(ValueError, match="Set CENSUS_API_KEY"):
        _get_json(Session(), "https://api.census.gov/data/2022/acs/acs5")


def test_acs_harmonization_conserves_counts_and_suppression():
    counts = pd.DataFrame({"GEOID": ["37001000100", "37001000200"], "population": [100, 50], "poor": [np.nan, 10]})
    crosswalk = pd.DataFrame({"source_geoid": ["37001000100", "37001000100", "37001000200"],
        "GEOID": ["37001000300", "37001000400", "37001000400"], "weight": [0.4, 0.6, 1]})
    output = harmonize_acs_counts(counts, crosswalk)
    assert output.population.sum() == 150
    assert output.poor.isna().all()
    crosswalk.loc[0, "weight"] = 0.2
    with pytest.raises(ValueError, match="summing to one"):
        harmonize_acs_counts(counts, crosswalk)


def test_county_join_is_flagged_proxy():
    panel = pd.DataFrame({"GEOID": ["37001000100", "37001000200"], "county_fips": ["37001"] * 2, "year": [2023] * 2})
    health = pd.DataFrame({"county_fips": ["37001"], "year": [2023], "ed_rate": [50]})
    output = align_health(panel, health, "county")
    assert output.ed_rate.tolist() == [50, 50]
    assert output.target_is_proxy.all()


@pytest.fixture
def zip_data():
    panel = pd.DataFrame({"GEOID": ["37001000100", "37001000200"], "year": [2023, 2023]})
    health = pd.DataFrame({"ZIP": ["27001", "27002"], "year": [2023, 2023],
                           "ed_rate": [100, 300], "senior_population": [1000, 100]})
    crosswalk = pd.DataFrame({"ZIP": ["27001", "27001", "27002"],
        "TRACT": ["37001000100", "37001000200", "37001000100"], "RES_RATIO": [0.5, 0.5, 1]})
    return panel, health, crosswalk


def test_zip_rates_allocate_numerator_and_denominator(zip_data):
    output = align_health(*zip_data[:2], "zip", zip_data[2])
    assert output.ed_rate.tolist() == pytest.approx([100_000 * (0.5 + 0.3) / 600, 100])


def test_zip_suppression_propagates(zip_data):
    panel, health, crosswalk = zip_data
    health.loc[1, "ed_rate"] = np.nan
    output = align_health(panel, health, "zip", crosswalk)
    assert pd.isna(output.ed_rate.iloc[0])
    assert output.ed_rate.iloc[1] == 100
    output = align_health(panel, health.iloc[:1], "zip", crosswalk)
    assert pd.isna(output.ed_rate.iloc[0])


def test_zip_rejects_reversed_weights(zip_data):
    panel, health, crosswalk = zip_data
    crosswalk.loc[0, "RES_RATIO"] = 0.7
    with pytest.raises(ValueError, match="sum one"):
        align_health(panel, health, "zip", crosswalk)


def test_health_csv_preserves_ids_and_suppression(tmp_path):
    path = tmp_path / "health.csv"
    path.write_text("GEOID,year,ed_visits,senior_population\n37001000100,2023,5,1000\n37001000200,2023,Suppressed,500\n")
    health = load_health(path, "tract")
    assert health.ed_rate.iloc[0] == 500
    assert pd.isna(health.ed_rate.iloc[1])
    assert normalize_id(pd.Series(["1234"]), 5).iloc[0] == "01234"
    with pytest.raises(ValueError):
        normalize_id(pd.Series([None]), 11)


def test_zonal_means_mask_codes_and_apply_scale(tmp_path):
    path = tmp_path / "test.tif"
    with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=1,
                       dtype="float32", crs=CRS, transform=from_origin(500000, 200020, 10, 10), nodata=-9999) as dst:
        dst.write(np.array([[10, 20], [255, -9999]], dtype="float32"), 1)
    tracts = gpd.GeoDataFrame(geometry=[box(500000, 200000, 500020, 200020)], crs=CRS)
    stats = zonal_mean(tracts, path, scale=2, offset=1, valid_min=0, valid_max=100)
    assert stats["mean"].iloc[0] == pytest.approx(31)
    assert stats["count"].iloc[0] == 2


def test_raster_reprojection_and_no_overlap(tmp_path):
    path = tmp_path / "geographic.tif"
    with rasterio.open(path, "w", driver="GTiff", width=20, height=20, count=1,
                       dtype="float32", crs=4326, transform=from_origin(-80, 36, 0.01, 0.01), nodata=-9999) as dst:
        dst.write(np.full((20, 20), 36, dtype="float32"), 1)
    zones = gpd.GeoDataFrame(geometry=[box(-79.98, 35.85, -79.85, 35.98), box(-78, 35, -77.9, 35.1)], crs=4326).to_crs(CRS)
    stats = zonal_mean(zones, path)
    assert stats["mean"].iloc[0] == pytest.approx(36)
    assert stats["count"].iloc[1] == 0
    assert pd.isna(stats["mean"].iloc[1])


def test_moran_handles_islands_and_constant_residuals():
    tracts, panel, _ = generate_synthetic_data(16)
    predictions = panel[panel.year == 2024][["GEOID", "year"]].copy()
    predictions["residual"] = 1
    assert "undefined" in residual_morans_i(tracts, predictions, permutations=9)[0]["status"]


def test_real_manifest_ingestion_offline(tmp_path):
    tracts, panel, _ = generate_synthetic_data(12)
    tracts.to_file(tmp_path / "tracts.geojson", driver="GeoJSON")
    annual = panel[panel.year == 2018]
    annual[["GEOID", *DEMOGRAPHICS]].to_csv(tmp_path / "acs.csv", index=False)
    annual[["GEOID", "year", "ed_rate"]].to_csv(tmp_path / "health.csv", index=False)
    raster = tmp_path / "raster.tif"
    with rasterio.open(raster, "w", driver="GTiff", width=100, height=100, count=1, dtype="float32",
                       crs=CRS, transform=from_origin(460000, 260000, 1000, 1000), nodata=-9999) as dst:
        dst.write(np.full((100, 100), 33, dtype="float32"), 1)
    config = {"boundary_year": 2022, "tracts_path": "tracts.geojson",
              "health": {"path": "health.csv", "geography": "tract", "age_group": "65+", "season": "JJA", "rate_per": 100000},
              "years": {"2018": {"acs_year": 2016, "demographics_csv": "acs.csv", **{
                  name: {"path": "raster.tif", "source_year": 2018} for name in ["lst_c", "pct_impervious", "pct_tree_canopy"]}}}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(config))
    _, output, metadata = load_real_data(path)
    assert output.lst_c.eq(33).all()
    assert output.ed_rate.notna().all()
    assert metadata["mode"] == "real"
    config["years"]["2018"]["acs_year"] = 2018
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="not available"):
        load_real_data(path)


def test_full_cli_and_saved_model(tmp_path):
    report = main(["--quick", "--n-tracts", "24", "--permutations", "19", "--output-dir", str(tmp_path)])
    expected = ["nc_senior_heat_risk_index.csv", "nc_senior_heat_risk_index.geojson", "nc_heat_risk_map.html",
                "feature_importance.png", "validation_report.json", "model_bundle.joblib", "test_predictions.csv"]
    assert all((tmp_path / name).stat().st_size > 0 for name in expected)
    geo = gpd.read_file(tmp_path / expected[1])
    assert geo.crs.to_epsg() == 4326
    assert len(geo) == 23
    assert geo[INDEX].between(0, 100).all()
    assert geo.risk_rank.tolist() == list(range(1, 24))
    content = (tmp_path / "nc_heat_risk_map.html").read_text()
    assert "SYNTHETIC DEMONSTRATION" in content and "L.geoJson" in content
    bundle = joblib.load(tmp_path / "model_bundle.joblib")
    panel = pd.read_csv(tmp_path / "model_panel.csv", dtype={"GEOID": str})
    latest = panel[panel.year == 2024].sort_values("GEOID")
    np.testing.assert_allclose(predict_rates(bundle["model"], latest), geo.sort_values("GEOID").predicted_ed_rate)
    assert report["provenance"]["mode"] == "synthetic"
    assert len(report["morans_i"]) == 2

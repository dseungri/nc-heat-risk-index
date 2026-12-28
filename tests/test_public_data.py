"""Public-source semantics, suppression, pagination, and reproducible analysis."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analyze_public_data import analyze, complete_county_panel, pairwise_associations, verify_snapshots
from src.public_data import arcgis_rows, clean_measure_values, extract_cdc_senior, normalize_hri, normalize_svi

DATA = Path(__file__).resolve().parents[1] / "data" / "public"


def test_missing_county_years_are_not_zero():
    source = pd.DataFrame({"county_fips": ["37001", "37001", "37003"], "year": [2022, 2023, 2023],
                           "ed_visits_all_ages": [0, 5, 3]})
    panel = complete_county_panel(source, pd.Series(["37001", "37003"]))
    assert len(panel) == 4
    assert panel.ed_visits_all_ages.isna().sum() == 1
    assert (panel.ed_visits_all_ages == 0).sum() == 1
    assert (~panel.source_row_present).sum() == 1


def test_public_suppression_and_infinite_values():
    values = clean_measure_values(pd.Series([0, 12, -999, "Suppressed", np.inf]))
    assert values.iloc[:2].tolist() == [0, 12]
    assert values.iloc[2:].isna().all()


def test_source_rate_unit_changes_fail():
    rows = pd.DataFrame({"measurevar_id": ["hri_hosp_count", "hri_hosp_rate"],
                         "measure4": ["Annual ED count", "Rate per 10,000"]})
    with pytest.raises(ValueError, match="units changed"):
        normalize_hri(rows)


def test_svi_poverty_is_not_senior_poverty():
    raw = pd.DataFrame({"FIPS": ["37001"], "COUNTY": ["Alamance"], "E_TOTPOP": [1000], "E_AGE65": [200],
        "EP_AGE65": [20], "EP_POV150": [30], "EP_DISABL": [10], "EP_NOVEH": [5], "RPL_THEMES": [-999]})
    normalized = normalize_svi(raw, 5)
    assert normalized.pct_population_below_150pct_poverty.iloc[0] == 30
    assert "pct_seniors_below_poverty" not in normalized
    assert pd.isna(normalized.svi_state_percentile.iloc[0])


def test_cdc_archived_age_and_suppression():
    payload = json.loads((DATA / "metadata/cdc_nc_seniors_2023.json").read_text())
    assert extract_cdc_senior(payload).ed_rate_per_100k_seniors.iloc[0] == 28.5
    payload["tableResult"][0]["suppressionFlag"] = "1"
    assert extract_cdc_senior(payload).ed_rate_per_100k_seniors.isna().all()
    payload["lookupList"]["1"][0]["itemName"] = "All ages"
    with pytest.raises(ValueError, match="NC/2023/65"):
        extract_cdc_senior(payload)


def test_arcgis_paging_detects_truncation(monkeypatch):
    responses = iter([{"fields": [{"name": "oid", "type": "esriFieldTypeOID"}]}, {"count": 3},
                      {"features": [{"attributes": {"oid": 1}}, {"attributes": {"oid": 2}}]}, {"features": []}])
    monkeypatch.setattr("src.public_data.checked_json", lambda *args, **kwargs: next(responses))
    with pytest.raises(ValueError, match="incomplete"):
        arcgis_rows(None, "https://example.com/FeatureServer/0", page_size=2)


def test_arcgis_paging_checks_unique_ids(monkeypatch):
    responses = iter([{"fields": [{"name": "oid", "type": "esriFieldTypeOID"}]}, {"count": 2},
                      {"features": [{"attributes": {"oid": 1}}, {"attributes": {"oid": 1}}]}])
    monkeypatch.setattr("src.public_data.checked_json", lambda *args, **kwargs: next(responses))
    with pytest.raises(ValueError, match="repeated rows"):
        arcgis_rows(None, "https://example.com/FeatureServer/0")


def test_pairwise_correlations_retain_sample_size():
    frame = pd.DataFrame({"ed_rate_all_ages_per_100k": [1, 2, 3, 100], "exposure": [2, 4, 6, np.nan]})
    result = pairwise_associations(frame, ["exposure"])
    assert result.n_counties.iloc[0] == 3
    assert result.pearson_r.iloc[0] == pytest.approx(1)


def test_public_file_hashes():
    manifest = verify_snapshots(DATA)
    assert len(manifest["sources"]) == 7


def test_public_analysis_end_to_end(tmp_path):
    result = analyze(DATA, tmp_path)
    assert result["county_year_rows_present"] == 785
    assert result["missing_county_years"] == 15
    assert result["balanced_counties"] == 93
    assert result["heat_tracts_without_svi"] == 1
    assert result["rate_unit_check_median_implied_population_over_acs_population"] == pytest.approx(1, abs=0.01)
    assert result["pct_matched_seniors_in_tracts_with_at_least_10_heat_days"] == pytest.approx(2.85212, abs=0.0001)
    assert "not senior-specific tract predictions" in (tmp_path / "nc_observed_heat_health_map.html").read_text()
    assert (tmp_path / "public_health_analysis.png").stat().st_size > 1000

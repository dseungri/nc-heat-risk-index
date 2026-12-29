"""Training-referenced risk normalization and interpretable spatial artifacts."""
from __future__ import annotations

import html
import json
import math
import os
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap
from folium.plugins import Fullscreen, Search
from sklearn.preprocessing import MinMaxScaler

from .preprocess import FEATURES, make_preprocessor
from .train import TrainingResult, predict_rates

INDEX = "NC_Senior_Heat_Risk_Index"
COLORS = {"Low": "#55a69b", "Moderate": "#e5ba62", "High": "#e78044", "Critical": "#aa3343"}
LABELS = {"lst_c": "Summer land surface temperature", "pct_impervious": "Impervious surface",
          "pct_tree_canopy": "Tree canopy", "pct_seniors": "Population aged 65+",
          "pct_seniors_living_alone": "Seniors living alone", "pct_seniors_below_poverty": "Senior poverty",
          "pct_housing_pre1980": "Housing built before 1980", "lst_x_senior_poverty": "Temperature × senior poverty"}


def assign_tiers(frame: pd.DataFrame) -> pd.DataFrame:
    """Rank raw predictions; include ceil(10% * n) critical tracts.

    GEOID breaks ties reproducibly, including saturated index scores. If every
    prediction is identical, all tiers are Moderate because risk is unresolved.
    """
    result = frame.sort_values(["predicted_ed_rate", "GEOID"], ascending=[False, True]).copy()
    result["risk_rank"] = np.arange(1, len(result) + 1)
    rank = result.risk_rank
    n = len(result)
    result["risk_tier"] = np.select(
        [rank <= math.ceil(n * 0.1), rank <= math.ceil(n * 0.25), rank <= math.ceil(n * 0.5)],
        ["Critical", "High", "Moderate"], default="Low")
    if np.ptp(result.predicted_ed_rate.to_numpy()) < 1e-12:
        result["risk_tier"] = "Moderate"
    return result.reset_index(drop=True)


def make_risk_index(frame: pd.DataFrame, result: TrainingResult) -> tuple[pd.DataFrame, dict, dict]:
    """Calibrate 0–100 scores against training predictions only, then freeze."""
    predictions = predict_rates(result.model, frame)
    reference = predict_rates(result.model, result.train)
    scaler = MinMaxScaler(feature_range=(0, 100), clip=True).fit(reference.reshape(-1, 1))
    constant = bool(np.ptp(reference) < 1e-12)
    scores = np.full(len(frame), 50.0) if constant else scaler.transform(predictions.reshape(-1, 1)).ravel()
    output = frame.copy()
    output["predicted_ed_rate"] = predictions
    output[INDEX] = scores
    output["selected_model"] = result.model_name
    output = assign_tiers(output)
    # A separate feature scaler is available for future exploratory composites;
    # it does not replace the supervised predicted-risk index.
    feature_scaler = make_preprocessor("minmax").fit(result.train[FEATURES])
    calibration = {"reference": "Predictions from the selected model on training-period features",
                   "minimum_rate": float(reference.min()), "maximum_rate": float(reference.max()),
                   "constant_reference": constant, "constant_reference_score": 50,
                   "clip_to_0_100": True, "below_reference_count": int((predictions < reference.min()).sum()),
                   "above_reference_count": int((predictions > reference.max()).sum()),
                   "tiers": "Annual rank: top ceil(10%) Critical, next to 25% High, next to 50% Moderate, rest Low; GEOID breaks ties. Constant predictions: Moderate.",
                   "critical_count": int((output.risk_tier == "Critical").sum())}
    bundle = {"model": result.model, "feature_names": FEATURES, "risk_scaler": scaler,
              "feature_minmax_preprocessor": feature_scaler, "calibration": calibration,
              "prediction_floor": 0.0}
    return output, calibration, bundle


def plot_importance(importance: pd.DataFrame, path: Path, model_name: str, simulated: bool) -> None:
    """Plot held-out permutation importance in rate-RMSE units with spread."""
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = importance.sort_values("importance")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False}):
        fig, ax = plt.subplots(figsize=(10.5, 5.7), layout="constrained")
        fig.set_facecolor("#f7f9fa")
        ax.set_facecolor("#f7f9fa")
        ax.barh([LABELS[x] for x in ordered.feature], ordered.importance, xerr=ordered["std"],
                color="#227e81", alpha=0.9, capsize=3, height=0.65)
        ax.axvline(0, color="#89959d", linewidth=0.8)
        ax.set_xlabel("Increase in held-out RMSE after permutation\n(visits per 100,000 seniors; bars show ±1 permutation SD)")
        ax.set_title(f"What drives the model?  |  {model_name.replace('_', ' ').title()}", loc="left", pad=20, weight="bold")
        fig.suptitle("SIMULATED DEMONSTRATION" if simulated else "Temporal holdout · diagnostic feature importance",
                     fontsize=10, color="#aa3343" if simulated else "#52636d", x=0.99, ha="right")
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        fig.savefig(path, dpi=180)
        plt.close(fig)


def create_map(spatial: gpd.GeoDataFrame, path: Path, metadata: dict) -> None:
    """Save a Folium choropleth with critical outlines, tooltips, and context."""
    geographic = spatial.to_crs(4326).copy()
    bounds = geographic.total_bounds
    year = int(geographic.year.iloc[0])
    simulated = metadata["mode"] == "simulated"
    mode_label = "SIMULATED DEMONSTRATION · FICTIONAL TRACTS" if simulated else "RETROSPECTIVE MODEL · AGES 65+"
    scope = ("Generated data demonstrate the pipeline. These polygons and scores do not represent real NC health risk."
             if simulated else metadata["validation_scope"])
    center = [(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2]
    map_ = folium.Map(location=center, zoom_start=8, tiles="OpenStreetMap", control_scale=True)
    map_.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]], padding=(30, 30))
    scale = LinearColormap(["#d9eee9", "#65ada0", "#ebcb78", "#e2824d", "#a32e42"], vmin=0, vmax=100)
    tooltip_fields = ["GEOID", "NAME", "risk_tier", "score_display", "rate_display", "lst_display", "poverty_display", "missing_feature_count"]
    geographic["NAME"] = geographic.NAME.map(lambda name: html.escape(str(name)))
    for source, target, suffix in [(INDEX, "score_display", " / 100"), ("predicted_ed_rate", "rate_display", " per 100,000"),
                                    ("lst_c", "lst_display", " °C"), ("pct_seniors_below_poverty", "poverty_display", "%")]:
        geographic[target] = geographic[source].map(lambda x: f"{x:.1f}{suffix}" if pd.notna(x) else "Missing · imputed for model")
    data = json.loads(geographic[[*tooltip_fields, INDEX, "geometry"]].to_json())
    tooltip = folium.GeoJsonTooltip(fields=tooltip_fields, aliases=["Tract", "Name", "Risk tier", "Risk index",
        "Predicted summer ED rate", "Summer surface temperature", "Seniors below poverty", "Missing predictors"],
        sticky=False, localize=True, style="font-family: system-ui; font-size: 12px; padding: 10px;")
    layer = folium.GeoJson(data, name="Predicted risk index", tooltip=tooltip,
                          style_function=lambda feature: {"fillColor": scale(feature["properties"][INDEX]),
                              "color": "#ffffff", "weight": 0.65, "fillOpacity": 0.85},
                          highlight_function=lambda _: {"weight": 2.5, "color": "#102f3b", "fillOpacity": 0.95}).add_to(map_)
    critical = {"type": "FeatureCollection", "features": [f for f in data["features"] if f["properties"]["risk_tier"] == "Critical"]}
    if critical["features"]:
        folium.GeoJson(critical, name="Critical · top 10% outlines", interactive=False,
                      style_function=lambda _: {"color": "#8a1932", "weight": 2.8, "fillOpacity": 0}).add_to(map_)
    Search(layer=layer, search_label="GEOID", placeholder="Find tract GEOID", collapsed=True).add_to(map_)
    Fullscreen(position="topright").add_to(map_)
    folium.LayerControl(position="topright", collapsed=False).add_to(map_)
    critical_count = len(critical["features"])
    header = f"""
    <style>.risk-card{{position:fixed;z-index:999;left:22px;top:22px;width:310px;max-width:calc(100vw - 100px);
    padding:20px 22px;background:rgba(255,255,255,.96);border-radius:12px;box-shadow:0 5px 30px #21354426;
    font-family:system-ui;color:#173b46;pointer-events:none}}.risk-card p{{margin:9px 0 0;font-size:12px;line-height:1.5}}
    .risk-legend{{position:fixed;z-index:999;bottom:28px;left:22px;background:white;padding:16px 20px;border-radius:10px;
    box-shadow:0 5px 30px #21354426;font:12px system-ui;color:#173b46;width:260px}}
    .leaflet-top.leaflet-left{{top:250px}}@media(max-width:600px){{.risk-card{{left:10px;top:10px;padding:12px;width:230px}}
    .risk-legend{{left:10px;width:215px;padding:12px}}.leaflet-control-layers{{max-width:140px}}}}</style>
    <section class="risk-card"><div style="font-size:9px;font-weight:750;letter-spacing:1.3px;color:#a32e42">{mode_label}</div>
    <h1 style="font-size:25px;line-height:1.15;margin:10px 0">North Carolina<br>Senior heat risk</h1>
    <p>Summer {year} · {len(geographic):,} tracts · <b>{critical_count} critical</b></p>
    <p>{html.escape(scope)}</p></section>
    <section class="risk-legend"><b>Predicted Risk Index</b><span style="float:right">0–100</span>
    <div style="height:9px;border-radius:5px;margin:10px 0 4px;background:linear-gradient(90deg,#d9eee9,#65ada0,#ebcb78,#e2824d,#a32e42)"></div>
    <div style="display:flex;justify-content:space-between"><span>Lower relative risk</span><span>Higher</span></div>
    <p style="line-height:1.5;margin-bottom:0"><span style="border:2px solid #8a1932;padding:0 5px;margin-right:5px"></span>Critical: highest-ranked 10%<br>
    Tiers reflect annual ranks; colors reflect scores.<br>Relative score · not illness probability.</p></section>"""
    map_.get_root().html.add_child(folium.Element(header))
    map_.save(str(path))


def export_outputs(tracts: gpd.GeoDataFrame, panel: pd.DataFrame, result: TrainingResult,
                   output_dir: Path, metadata: dict, map_year: int | None = None) -> dict[str, Any]:
    """Export the requested artifacts plus audit data and a fitted model bundle."""
    output_dir.mkdir(parents=True, exist_ok=True)
    year = int(panel.year.max()) if map_year is None else map_year
    latest = panel[panel.year == year].copy()
    if latest.empty:
        raise ValueError(f"No feature rows for map year {year}.")
    scored, calibration, bundle = make_risk_index(latest, result)
    attributes = scored.drop(columns=["NAME", "county_fips"], errors="ignore")
    spatial = tracts.merge(attributes, on="GEOID", validate="one_to_one").sort_values("risk_rank")
    spatial["data_source"] = metadata["mode"]
    spatial.drop(columns="geometry").to_csv(output_dir / "nc_senior_heat_risk_index.csv", index=False)
    # RFC 7946 GeoJSON is WGS84; processing and spatial statistics use EPSG:32119.
    spatial.to_crs(4326).to_file(output_dir / "nc_senior_heat_risk_index.geojson", driver="GeoJSON", index=False)
    create_map(spatial, output_dir / "nc_heat_risk_map.html", metadata)
    plot_importance(result.importance, output_dir / "feature_importance.png", result.model_name, metadata["mode"] == "simulated")
    result.importance.to_csv(output_dir / "feature_importance.csv", index=False)
    result.test_predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    panel.to_csv(output_dir / "model_panel.csv", index=False)
    report = {**result.report, "provenance": metadata, "index_calibration": calibration,
              "map_year": year, "map_tract_count": len(spatial)}
    (output_dir / "validation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    bundle["provenance"] = metadata
    bundle["model_name"] = result.model_name
    joblib.dump(bundle, output_dir / "model_bundle.joblib")
    return report

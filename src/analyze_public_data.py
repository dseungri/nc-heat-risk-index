"""Analyze acquired public observations without claiming senior tract validation.

Run offline after downloading: ``python -m src.analyze_public_data``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap

from .public_data import CDC_SENIOR_URL

RATE = "ed_rate_all_ages_per_100k"


def complete_county_panel(hri: pd.DataFrame, county_ids: pd.Series) -> pd.DataFrame:
    """Make absent county-years explicit; missing records never imply zero visits."""
    if hri.duplicated(["county_fips", "year"]).any():
        raise ValueError("Duplicate county-year observations.")
    grid = pd.MultiIndex.from_product([sorted(county_ids), sorted(hri.year.unique())],
                                      names=["county_fips", "year"]).to_frame(index=False)
    panel = grid.merge(hri, how="left", on=["county_fips", "year"], validate="one_to_one", indicator=True)
    panel["source_row_present"] = panel.pop("_merge").eq("both")
    return panel


def pairwise_associations(frame: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """Describe cross-county associations; report no independence-based p-values."""
    records = []
    for col in variables:
        pair = frame[[RATE, col]].dropna()
        usable = len(pair) >= 3 and pair[col].nunique() > 1 and pair[RATE].nunique() > 1
        records.append({"feature": col, "n_counties": len(pair),
                        "pearson_r": pair[RATE].corr(pair[col]) if usable else None,
                        "spearman_rho": pair[RATE].corr(pair[col], method="spearman") if usable else None})
    return pd.DataFrame(records)


def verify_snapshots(data_dir: Path) -> dict:
    """Fail if a curated input differs from its recorded download hash."""
    manifest = json.loads((data_dir / "source_manifest.json").read_text())
    for item in manifest["sources"]:
        actual = hashlib.sha256((data_dir / item["file"]).read_bytes()).hexdigest()
        if actual != item["sha256"]:
            raise ValueError(f"Public snapshot hash mismatch: {item['file']}")
    return manifest


def markdown_table(frame: pd.DataFrame, decimals: int = 2) -> str:
    """Write a compact Markdown table without adding a formatting dependency."""
    rows = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        def fmt(value):
            if pd.isna(value):
                return "Missing"
            return f"{value:.{decimals}f}" if isinstance(value, (float, np.floating)) else str(value)
        rows.append("| " + " | ".join(fmt(v) for v in values) + " |")
    return "\n".join(rows)


def draw_charts(annual: pd.DataFrame, latest: pd.DataFrame, path: Path) -> None:
    """Visualize observed trends, geographic variation, and ecological associations."""
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
        fig.suptitle("North Carolina · observed heat-health patterns\nPublic data; all-age county outcomes, not a senior risk prediction", fontsize=16)
        axes[0, 0].plot(annual.year, annual.published_visits_sum, "o-", label="Sum of published county counts", color="#227e81")
        axes[0, 0].plot(annual.year, annual.balanced_county_visits_sum, "s--", label="Same counties observed in every year", color="#b66637")
        axes[0, 0].set(title="Annual ED counts · changing coverage matters", ylabel="Reported heat-related ED visits")
        axes[0, 0].legend(fontsize=8)
        top = latest.nlargest(10, RATE).sort_values(RATE)
        axes[0, 1].barh(top.county, top[RATE], color="#b44c59")
        axes[0, 1].set(title="Highest reported county rates · 2023", xlabel="Annual ED visits per 100,000 residents (source label)")
        for row, y in zip(top.itertuples(), range(len(top))):
            axes[0, 1].text(3, y, f"{int(row.ed_visits_all_ages)} visits", va="center", color="white", fontsize=8)
        axes[1, 0].scatter(latest.mean_tract_extreme_heat_days, latest[RATE], color="#227e81", alpha=0.7, edgecolor="white")
        axes[1, 0].set(title="Heat exposure and observed ED rates · 2023", xlabel="Mean extreme heat days across county tracts\n(equal tract weights; modeled exposure)", ylabel="All-age ED rate per 100,000 (source label)")
        axes[1, 1].scatter(latest.pct_seniors, latest[RATE], color="#7c6fa6", alpha=0.7, edgecolor="white")
        axes[1, 1].set(title="Senior population share and all-age outcomes", xlabel="Residents aged 65+ (%) · ACS 2018–2022", ylabel="2023 all-age ED rate per 100,000 (source label)")
        for ax in axes.flat:
            ax.grid(alpha=0.15)
            ax.set_axisbelow(True)
        fig.savefig(path, dpi=170)
        plt.close(fig)


def observed_map(counties: gpd.GeoDataFrame, latest: pd.DataFrame, path: Path) -> None:
    """Map real county observations with missing values and population context."""
    joined = counties.merge(latest.drop(columns="county"), on="county_fips", how="left", validate="one_to_one").to_crs(4326)
    joined["ed_rate_display"] = joined[RATE].map(lambda x: f"{x:.1f}" if pd.notna(x) else "Not published; not zero")
    joined["visit_display"] = joined.ed_visits_all_ages.map(lambda x: str(int(x)) if pd.notna(x) else "Not published")
    joined["senior_display"] = joined.pct_seniors.map(lambda x: f"{x:.1f}%" if pd.notna(x) else "Missing")
    joined["heat_display"] = joined.mean_tract_extreme_heat_days.map(lambda x: f"{x:.1f}" if pd.notna(x) else "Missing")
    fields = ["county", "county_fips", "ed_rate_display", "visit_display", "senior_display", "heat_display"]
    data = json.loads(joined[[*fields, RATE, "geometry"]].to_json())
    map_ = folium.Map(location=[35.5, -79.6], zoom_start=7, tiles="OpenStreetMap", control_scale=True)
    scale = LinearColormap(["#e5f3ed", "#6ba8a0", "#e6b565", "#b34152"], vmin=0, vmax=float(joined[RATE].max()))
    scale.caption = "2023 all-age ED visits per 100,000 residents (layer-defined units)"
    scale.add_to(map_)
    folium.GeoJson(data, name="Observed county rates · 2023",
        style_function=lambda f: {"fillColor": "#bfc3c6" if f["properties"][RATE] is None else scale(f["properties"][RATE]),
                                   "color": "white", "weight": 1, "fillOpacity": 0.85},
        highlight_function=lambda _: {"weight": 3, "color": "#193e4b"},
        tooltip=folium.GeoJsonTooltip(fields=fields, aliases=["County", "FIPS", "Annual all-age ED rate / 100k",
            "Published ED count", "Senior share (ACS 2018–2022)", "Mean tract heat days (2023)"], sticky=False)).add_to(map_)
    folium.LayerControl().add_to(map_)
    bounds = joined.total_bounds
    map_.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]])
    map_.get_root().html.add_child(folium.Element("""
    <aside style="position:fixed;top:18px;left:60px;z-index:999;background:white;padding:18px 22px;border-radius:10px;
    box-shadow:0 3px 18px #0002;font:13px system-ui;max-width:330px;color:#193e4b">
    <div style="font-size:10px;letter-spacing:1px;color:#a43547;font-weight:bold">REAL PUBLIC OBSERVATIONS · ALL AGES</div>
    <h1 style="font-size:22px;margin:8px 0">NC heat-related ED visits</h1>
    Annual county data · 2023<br><br>This map shows published county observations, not senior-specific tract predictions.
    Gray means no published rate. Rate units follow the data-layer label; StoryMap prose differs. See the analysis report.</aside>"""))
    map_.save(str(path))


def analyze(data_dir: Path = Path("data/public"), output: Path = Path("reports/public-data")) -> dict:
    """Produce a source-audited descriptive report, joinable panel, charts, and map."""
    manifest = verify_snapshots(data_dir)
    output.mkdir(parents=True, exist_ok=True)

    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(data_dir / name, dtype={"county_fips": str, "GEOID": str, "state_fips": str})

    hri = read("nc_county_heat_ed_2016_2023.csv")
    heat = read("nc_tract_extreme_heat_days_2016_2023.csv")
    svi = read("nc_county_svi_2022.csv")
    svi_tract = read("nc_tract_svi_2022.csv")
    conditions = read("nc_county_chronic_conditions_2018_2021.csv")
    senior = read("nc_state_senior_heat_ed_2023.csv")
    panel = complete_county_panel(hri, svi.county_fips)
    panel = panel.drop(columns="county").merge(svi[["county_fips", "county"]], on="county_fips", validate="many_to_one")
    county_heat = heat.groupby(["county_fips", "year"]).agg(
        mean_tract_extreme_heat_days=("extreme_heat_days", "mean"),
        heat_tract_count=("GEOID", "nunique"), heat_valid_tract_count=("extreme_heat_days", "count")).reset_index()
    panel = panel.merge(county_heat, on=["county_fips", "year"], how="left", validate="one_to_one")
    annual = panel.groupby("year").agg(published_counties=("ed_visits_all_ages", "count"),
        published_visits_sum=("ed_visits_all_ages", lambda x: x.sum(min_count=1)),
        median_county_rate=(RATE, "median")).reset_index()
    annual["unpublished_counties"] = len(svi) - annual.published_counties
    balanced = panel.groupby("county_fips").ed_visits_all_ages.apply(lambda x: x.notna().all())
    balanced_ids = balanced.index[balanced]
    balanced_sum = panel[panel.county_fips.isin(balanced_ids)].groupby("year").ed_visits_all_ages.sum()
    annual["balanced_county_visits_sum"] = annual.year.map(balanced_sum)
    annual["balanced_counties"] = len(balanced_ids)
    latest_year = int(hri.year.max())
    latest = panel[panel.year == latest_year].merge(svi.drop(columns="county"), on="county_fips", validate="one_to_one")
    last_conditions = conditions[conditions.year == conditions.year.max()].pivot(index="county_fips", columns="measure", values="value").reset_index()
    latest = latest.merge(last_conditions, on="county_fips", how="left", validate="one_to_one")
    features = ["mean_tract_extreme_heat_days", "pct_seniors", "pct_population_below_150pct_poverty",
                "pct_civilian_noninstitutionalized_disabled", "pct_households_without_vehicle", "svi_state_percentile",
                "diabetes_percent", "ckd_percent"]
    associations = pairwise_associations(latest, features)
    panel.to_csv(output / "county_year_observations.csv", index=False)
    annual.to_csv(output / "annual_summary.csv", index=False)
    latest.sort_values(RATE, ascending=False, na_position="last").to_csv(output / "county_context_2023.csv", index=False)
    associations.to_csv(output / "county_associations_2023.csv", index=False)
    missing = panel.loc[~panel.source_row_present, ["county_fips", "county", "year"]]
    missing.to_csv(output / "unpublished_county_years.csv", index=False)

    tracts = heat[heat.year == latest_year].merge(svi_tract.drop(columns=["county", "county_fips"]), on="GEOID", how="left", validate="one_to_one", indicator=True)
    tracts["at_least_10_heat_days"] = tracts.extreme_heat_days >= 10
    tracts.to_csv(output / "tract_exposure_and_seniors_2023.csv", index=False)
    senior_known = tracts.senior_population.notna() & tracts.extreme_heat_days.notna()
    exposed_seniors = float(tracts.loc[senior_known & tracts.at_least_10_heat_days, "senior_population"].sum())
    all_seniors = float(tracts.loc[senior_known, "senior_population"].sum())
    rate_check = panel[panel.year == 2022].merge(svi[["county_fips", "population"]], on="county_fips")
    valid = (rate_check[RATE] > 0) & (rate_check.ed_visits_all_ages > 0)
    implied_ratio = (100000 * rate_check.loc[valid, "ed_visits_all_ages"] / rate_check.loc[valid, RATE]) / rate_check.loc[valid, "population"]
    top = latest.nlargest(10, RATE)[["county", "ed_visits_all_ages", RATE, "pct_seniors"]]
    summary = {
        "analysis_type": "Descriptive observations only; not validation of the senior tract ML model",
        "source_retrieved_at": manifest["retrieved_at"], "health_years": sorted(int(x) for x in hri.year.unique()),
        "county_year_rows_present": len(hri), "county_year_rows_expected": len(panel), "missing_county_years": len(missing),
        "balanced_counties": len(balanced_ids), "heat_tract_year_rows": len(heat), "svi_tracts": len(svi_tract),
        "cdc_2023_senior_statewide_rate": float(senior.ed_rate_per_100k_seniors.iloc[0]),
        "2023_counties_with_rates": int(latest[RATE].notna().sum()),
        "heat_tracts_without_svi": int((tracts._merge == "left_only").sum()),
        "svi_tracts_without_heat": len(set(svi_tract.GEOID) - set(tracts.GEOID)),
        "senior_population_in_tracts_with_at_least_10_heat_days": exposed_seniors,
        "senior_population_with_matched_exposure": all_seniors,
        "pct_matched_seniors_in_tracts_with_at_least_10_heat_days": 100 * exposed_seniors / all_seniors,
        "rate_unit_check_median_implied_population_over_acs_population": float(implied_ratio.median()),
        "rate_unit_check_n": int(valid.sum()),
        "balanced_county_change_2022_to_2023_pct": 100 * (float(balanced_sum.loc[2023]) / float(balanced_sum.loc[2022]) - 1),
        "limitations": manifest["limitations"] + [
            "Unpublished county-years are unknown, not zeros; published-count sums are not complete statewide totals.",
            "County exposure is the equal-weight mean of tract values, not population-weighted exposure.",
            "County associations are ecological, spatially dependent, and noncausal; no p-values are presented.",
            "ACS 2018–2022 and condition prevalence 2021 provide contextual comparisons, not a prospective training design.",
            "Tract senior exposure uses a fixed ACS 2018–2022 population snapshot with 2023 modeled heat.",
        ]}
    (output / "analysis_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    counties = gpd.read_file(data_dir / "nc_counties_simplified.geojson")
    counties["county_fips"] = "37" + counties.FIPS.astype(str).str.zfill(3)
    counties = counties.rename(columns={"County": "county"})
    observed_map(counties[["county_fips", "county", "geometry"]], latest, output / "nc_observed_heat_health_map.html")
    draw_charts(annual, latest, output / "public_health_analysis.png")

    table = annual[["year", "published_counties", "unpublished_counties", "published_visits_sum", "balanced_county_visits_sum"]]
    lines = ["# Real public-data analysis: North Carolina heat and health", "",
        f"Snapshot retrieved: {manifest['retrieved_at']}. Reproduce offline with `python -m src.analyze_public_data`.", "",
        "**This is a descriptive analysis of real observations. It is not a validated senior-specific tract risk index.**", "",
        "## Findings", "",
        f"- The NC county dataset contains **{len(hri)} of {len(panel)} possible county-years** for 2016–2023. The {len(missing)} absent records are retained as unknown. There are {len(balanced_ids)} counties observed in every year.",
        f"- Published 2023 county counts sum to **{int(annual.loc[annual.year == 2023, 'published_visits_sum'].iloc[0]):,} visits across {int(latest[RATE].notna().sum())} counties**. This is not a complete statewide total and is not senior-specific.",
        f"- Among the same {len(balanced_ids)} counties observed in all years, reported visits changed **{summary['balanced_county_change_2022_to_2023_pct']:+.1f}% from 2022 to 2023**. This comparison controls coverage, not population growth, coding changes, or confounding.",
        f"- CDC Tracking returned an **annual statewide age-65+ ED rate of {summary['cdc_2023_senior_statewide_rate']:.1f} per 100,000 seniors in 2023**. It is one state-year observation, not a county or tract outcome panel.",
        f"- The tract join places **{exposed_seniors:,.0f} estimated seniors ({100 * exposed_seniors / all_seniors:.1f}% of matched seniors)** in tracts with at least 10 modeled extreme-heat days in 2023. This combines ACS 2018–2022 populations with 2023 exposure; it is not a count of illnesses.", "",
        "## Annual county observations", "", markdown_table(table, 0), "",
        "`published_visits_sum` sums available counts. `balanced_county_visits_sum` uses the same fully observed counties each year. See [unpublished records](unpublished_county_years.csv).", "",
        "## Highest published all-age county rates in 2023", "", markdown_table(top, 1), "",
        "Small counts make rankings unstable; these are not clinical risk tiers. Rates follow the layer's per-100,000 label.", "",
        "## Cross-county associations", "", markdown_table(associations, 3), "",
        "Pearson r describes linear association; Spearman rho describes rank association. Each uses only counties with both values. Neither establishes causation or an individual senior's risk. Spatial dependence, access to care, reporting, occupational exposure, population structure, and other confounders can affect these patterns. Disease prevalence is age-adjusted for adults 18+, dated 2021; demographic estimates cover 2018–2022.", "",
        "## Source checks and limitations", "",
        f"- **Rate-unit conflict:** StoryMap prose describes rates per 10,000, but the actual layer labels them per 100,000. Using count/rate to infer population at the 100,000 scale yields a median ratio of **{implied_ratio.median():.3f}** relative to independent ACS county population estimates ({int(valid.sum())} comparisons in 2022). That supports the layer scale; the reference populations are not exactly the same vintage. Both the conflict and original labels are preserved.",
        f"- **Geographic coverage:** {len(heat):,} heat tract-year records; {len(svi_tract):,} SVI tracts. In 2023, {summary['heat_tracts_without_svi']} heat tracts lack SVI matches and {summary['svi_tracts_without_heat']} SVI tracts lack heat matches. Missing demographic values and Census sentinel codes are not zero-filled.",
        "- **Case definition/period:** the county layer says annual ED visits; it supplies no month or age filter. NC weekly surveillance separately uses May–September. We do not equate either with June–August senior visits.",
        "- **Heat exposure:** modeled heat-index exceedance days are distinct from satellite land-surface temperature. The NC StoryMap describes a 95°F maximum heat-index threshold; the raw layer has limited methodological metadata. Verify threshold/product lineage before causal or predictive use.",
        "- **Demographics:** SVI poverty refers to all-age population below 150% of poverty, not seniors below 100%. SVI itself is a general vulnerability index, not a heat-illness prediction. ACS margins of error are not propagated here.",
        "- **CDC access:** a successful senior response is archived with age/year/geography labels. Subsequent anonymous API requests were rate-limited; older geographic discovery endpoints returned disabled responses. No absent outcome values were fabricated.", "",
        "## What is still needed for the original model", "",
        "An observed multi-year age-65+, June–August ED count/rate panel with senior denominators and consistent tract geography (or source-geography evaluation), plus historically aligned LST, canopy, impervious surface, senior-alone, senior-poverty, and older-housing predictors. The public observations acquired here do not satisfy that target contract. The original ML pipeline remains available in synthetic/local-input modes; it has not been relabeled as validated on these datasets.", "",
        "## Files", "",
        "- [Interactive map of real county observations](nc_observed_heat_health_map.html) — download and open in a browser; GitHub does not execute HTML previews.",
        "- [Analysis chart](public_health_analysis.png)",
        "- [Joined county context](county_context_2023.csv), [tract exposure and senior population](tract_exposure_and_seniors_2023.csv), and [machine-readable summary](analysis_summary.json)",
        "- [Source manifest and file hashes](../../data/public/source_manifest.json)", "",
        "## Public sources", "",
        "- [NC Climate Impact Compendium: Extreme Heat](https://storymaps.arcgis.com/stories/aef94a8c87fd4cc2ac606f100b673537), with the feature-service endpoints recorded in the manifest.",
        "- [NC heat-health reports and surveillance context](https://www.dph.ncdhhs.gov/programs/epidemiology/occupational-and-environmental-epidemiology/climate-and-your-health/extreme-heat/nc-heat-health-data-and-reports).",
        "- [CDC/ATSDR SVI data](https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html) and [2022 data dictionary](https://www.atsdr.cdc.gov/place-health/media/pdfs/2025/01/SVI2022Documentation.pdf). Suggested attribution: CDC/ATSDR/GRASP, Social Vulnerability Index 2022, North Carolina database, accessed 2026-12-28.",
        f"- [CDC Tracking annual senior rate query]({CDC_SENIOR_URL}) — use the archived response if the public API is rate-limited.", ""]
    (output / "README.md").write_text("\n".join(lines))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-dir", type=Path, default=Path("data/public"))
    cli.add_argument("--output-dir", type=Path, default=Path("reports/public-data"))
    args = cli.parse_args()
    print(json.dumps(analyze(args.data_dir, args.output_dir), indent=2))

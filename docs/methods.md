# North Carolina senior heat-risk pipeline

An end-to-end Python spatial ML pipeline for summer heat-related emergency department visits among adults aged 65+, with a relative **Predictive Risk Index (0–100)** and an interactive tract map.

**The included run uses generated observations and fictional tract polygons. Its metrics validate software behavior, not real North Carolina health risk.** Real-data mode accepts local health/raster inputs and fetches ACS estimates and TIGER/Line boundaries. It never substitutes simulated observations when an input is missing.

## Real public datasets and analysis

The repository also includes **acquired public observations**, kept distinct from the simulated ML demonstration:

- [Real-data analysis report](../reports/public-data/README.md), including county trends, missing-data coverage, ecological associations, and source-definition checks.
- [Real county heat-health map](../reports/public-data/nc_observed_heat_health_map.html) and [analysis chart](../reports/public-data/public_health_analysis.png). Download HTML maps and open them locally; GitHub does not run HTML previews.
- [Source manifest](../data/public/source_manifest.json) with public download endpoints, retrieval dates, and SHA-256 hashes.
- NC county annual heat-related ED observations for **2016–2023** (785 published county-years), **21,288 tract-year heat-exposure records**, CDC/ATSDR 2022 SVI observations for **2,660 tracts and all 100 counties**, county chronic-condition prevalence, and one CDC **statewide age-65+ rate for 2023**.

The county outcomes have no age or month strata, so they cannot validate the original senior-specific June–August tract model. No senior outcomes are inferred from all-age data. The report explains the remaining data requirements.

```bash
python -m src.analyze_public_data          # reproduce analysis offline from committed snapshots
python -m src.public_data                  # refresh public downloads; requires internet
python -m src.analyze_public_data          # analyze refreshed snapshots
```

The archived CDC senior response is preserved because subsequent anonymous API calls were rate-limited. Download refresh does not retry around that limit. All public data are aggregate geographic observations. Raw downloads and runtime caches stay local; normalized public snapshots, provenance, reports, and selected demo artifacts are versioned.

The [simulated demo outputs](../reports/simulated-demo/README.md) are also included for immediate inspection. Model binaries and Python environments are regenerated locally using the commands below.

## Run immediately

Python 3.11+ is recommended. This workspace was tested using Python 3.14.6. Use a virtual environment; geospatial packages need compatible binary wheels.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

The default run creates 160 fictional polygons, excludes one zero-population polygon, trains on 2018–2022, tests on 2023–2024, and maps 2024. It needs no data downloads or API credentials after dependency installation. Viewing the HTML map requires internet access for Leaflet assets and map tiles.

```bash
python main.py --quick                     # smaller RF tuning grid
python main.py --n-tracts 500 --n-jobs -1    # larger demo, parallel tuning
python -m pytest -q                        # offline regression/integration tests
python main.py --help
```

Open `output/nc_heat_risk_map.html` in a browser. Running again replaces artifacts in the chosen output directory; use `--output-dir` to preserve earlier experiments.

## Outputs

| File in `output/` | Contents |
| --- | --- |
| `nc_senior_heat_risk_index.csv` | Latest-year tracts ranked by predicted risk, with features, tiers, provenance, and missing-feature counts |
| `nc_senior_heat_risk_index.geojson` | Same results with WGS84 polygons for interoperable web mapping |
| `nc_heat_risk_map.html` | Searchable Folium choropleth, critical outlines, and hover values |
| `feature_importance.png` / `.csv` | Held-out permutation importance and its variability |
| `validation_report.json` | CV/test metrics, annual Moran's I, calibration, input quality, versions, and limitations |
| `test_predictions.csv` | Held-out observed/predicted rates and residuals |
| `model_panel.csv` | Cleaned tract-year input panel, before learned imputation |
| `model_bundle.joblib` | Fitted model, feature order, training-fitted index scaler, and feature MinMax preprocessor |

Only load trusted joblib files. All analysis polygons and warped rasters use **EPSG:32119 (NAD83 / North Carolina)**; GeoJSON uses EPSG:4326 as required by modern web mapping.

## How validation works

`src/train.py` compares a standardized Ridge baseline with a Random Forest regressor. Ridge is appropriate for the supplied continuous rate target; a Negative Binomial model would instead require counts and an appropriate population offset.

- Temporal CV expands from two training years to one complete validation year at a time: 2018–2019 → 2020, 2018–2020 → 2021, 2018–2021 → 2022. All tracts for a year stay together.
- Median imputers and the Ridge StandardScaler are fitted inside each CV training fold. No outcome is imputed, and entirely missing training-fold features raise an error.
- Both models are tuned with `GridSearchCV`. The model with the lowest mean training-CV RMSE is selected **before** scoring the 2023–2024 test set. Reports include R², RMSE, and MAE overall and by year for both models.
- The selected model stays trained through 2022; it is not silently refitted on test outcomes before mapping. All negative rate predictions are floored at zero consistently during CV, testing, and export.
- Global Moran's I is computed separately for each held-out year using row-standardized Queen contiguity. Islands are excluded and listed, rather than assigned arbitrary neighbors. Constant residuals or fewer than four usable tracts receive an explicit undefined status. `p_sim` is ESDA's exploratory permutation pseudo-p; multiple annual tests are not adjusted.
- Feature importance is the increase in held-out RMSE when a feature is permuted. It is diagnostic, not used to select features, and is not a causal effect. Correlated variables can share importance.

This assesses later summers for the same geography. It does not establish performance in unseen regions. Same-summer LST supports **retrospective exposure-based estimation**, not a forecast available before summer. To evaluate operational forecasts, supply only predictors available at the forecast issuance time and rerun validation.

## Risk scores and tiers

The selected model's predictions on its training-period features define a fixed MinMax calibration:

```text
index = clip(100 * (predicted_rate - training_prediction_min)
                  / (training_prediction_max - training_prediction_min), 0, 100)
```

This uses no held-out outcome information. Future scores may saturate at 0 or 100; counts are reported. A constant training prediction range yields a neutral score of 50. The index is a relative model score, not an illness probability or a validated clinical cutoff. It must be recalibrated explicitly if the fitted model/reference population changes.

Tiers are assigned by the mapped year's descending raw predicted rate: top `ceil(10% × N)` **Critical**, through the top 25% **High**, through the top 50% **Moderate**, remainder **Low**. GEOID breaks tied predictions reproducibly; tied boundary cases are not meaningfully different. If all predictions are equal, all tracts are Moderate. Color indicates the continuous score, while the outline highlights Critical tracts. The separately saved 0–1 feature scaler supports exploratory composite work; it does not determine this supervised index.

## Connect real data

Copy `config/real.example.json` to your own manifest, replace the placeholder paths, and run:

```bash
export CENSUS_API_KEY='your-key'  # needed for live ACS queries; never saved
python main.py --mode real --config config/real.json
```

Paths are relative to the manifest file. Set `tracts_path` to a fixed-vintage local vector file with `GEOID`, or leave it null to fetch NC TIGER/Line tracts through `pygris`. `boundary_year` documents that vintage. The example uses 2022 boundaries and annual, externally harmonized demographic CSVs. Remove `demographics_csv` from a year's entry to fetch ACS automatically.

The live Census endpoint returned a “Missing Key” page during this project's verification. Obtain a [Census API key](https://api.census.gov/data/key_signup.html) for live queries. Local demographic CSVs and previously cached counts do not need a key. API error messages omit credential-bearing URLs.

### Environmental rasters

Each annual entry needs `lst_c`, `pct_impervious`, and `pct_tree_canopy` objects with `path` and `source_year`. Optional `scale`, `offset`, `valid_min`, `valid_max`, and `nodata` describe the raw band. Future-dated rasters are rejected. Input preparation must ensure the year metadata are accurate.

- LST must be a cloud/QA-masked June–August Landsat 8/9 surface-temperature composite. Units after conversion must be Celsius. For raw Landsat Collection 2 Level-2 ST pixels, the commonly specified transformation is `DN * 0.00341802 + 149 - 273.15`; verify the product metadata. A preconverted Celsius GeoTIFF uses scale 1 and offset 0. The pipeline does not perform cloud screening or assemble summer composites.
- NLCD inputs must be continuous percentage products, not categorical land-cover class codes. Percentage values outside 0–100 are excluded, including common special codes. Set the source nodata explicitly when not embedded in the raster.
- Rasters are warped to EPSG:32119 using nearest-neighbor resampling, then processed in blocks. Zonal means use pixel-center inclusion (`all_touched=False`) and valid pixels only. Per-tract pixel counts are retained; zero coverage becomes missing. Means are not exact area-weighted polygon integrals, and no minimum-coverage threshold is enforced.

### ACS demographics

The Census API loader requests NC tract ACS 5-year estimates, masks negative missing/suppression codes, and caches raw count components. It derives:

| Predictor | Numerator / denominator |
| --- | --- |
| `pct_seniors` | B01001 age-65+ male/female bins / total population |
| `pct_seniors_living_alone` | B09020 male + female seniors living alone / all seniors in B09020 |
| `pct_seniors_below_poverty` | B17001 age-65+ below-poverty bins / age-65+ population for whom poverty status is determined |
| `pct_housing_pre1980` | B25034 housing bins before 1980 / total housing units |

Housing bins are chosen from each vintage's variable labels because row numbers can change. A zero denominator becomes missing; missing constituent counts do not turn into zero. ACS margin-of-error uncertainty is not propagated. Overlapping 5-year estimates are temporally correlated. Older housing is an imperfect proxy for insulation/AC, not a direct measurement.

Use `acs_year <= outcome_year - 2` to avoid relying on an ACS release unavailable before that summer. A feature CSV must contain `GEOID,population,senior_population,pct_seniors,pct_seniors_living_alone,pct_seniors_below_poverty,pct_housing_pre1980`. Percentages use 0–100 units, and every boundary tract must appear exactly once. The manifest's `acs_year` still applies to these files.

**2010/2020 tract changes require harmonization.** Automatic fetching rejects mismatched vintage regimes unless you provide `acs_crosswalk_csv`. That CSV contains `source_geoid,GEOID,weight`, with complete source coverage and weights summing to one per source tract. Counts are allocated before percentages are calculated. Choose defensible population/housing relationships and document their approximation; a single allocation weight for every count universe is imperfect. Alternatively, prepare harmonized demographic CSVs yourself. Exact matching GEOID sets are enforced, but correct polygon lineage and within-regime boundary changes still require source review.

### Health outcomes and geography

Prepare annual **June–August, age-65+** NC DHHS/CDC Tracking extracts. The manifest explicitly declares `age_group: "65+"`, `season: "JJA"`, and `rate_per: 100000`. This attests to filtering already performed; the pipeline cannot infer those definitions from an arbitrary agency file. Retain suppression strings or missing cells. Do not convert suppressed counts to zero, and do not supply all-age or age-adjusted rates as senior crude rates.

One row per source geography/year:

```csv
GEOID,year,ed_visits,senior_population
37001020100,2023,5,1000
37001020200,2023,Suppressed,800
```

Alternatively supply `ed_rate` in visits per 100,000 seniors. Visits are not necessarily unique people. Schema examples live in `data/examples/`.

- **Tract:** `geography: "tract"`, ID column `GEOID`.
- **County:** `geography: "county"`, ID column `county_fips`. The county rate is joined to its tracts as a uniform-risk proxy; this does not invent within-county observed differences.
- **ZIP:** `geography: "zip"`, ID column `ZIP`; include source `senior_population` even when supplying rates. Add `crosswalk_path` for a HUD **ZIP-to-tract** CSV with `ZIP,TRACT,RES_RATIO` and optional `year`. Ratios must sum to one per source ZIP/year. Keep complete source ZIP allocation rows, including any outside NC, rather than renormalizing a state-filtered crosswalk. Visits and denominators are both allocated and summed before calculating a tract rate. Any missing/suppressed contributing source suppresses the receiving tract target.

HUD ratios describe residential addresses, not the senior population. A static crosswalk is supported but assumes stable relationships for all years; annual crosswalk rows are preferable. Tract vintage must match the analysis grid. HUD's 2023 Q1 release switched to 2020 Census geography; earlier releases use older geography.

**Coarse-source outcomes cannot validate tract-level health risk.** County/ZIP runs mark targets as proxies in outputs, reports, and maps. Their tract-level metrics and Moran diagnostics are descriptive and have dependent pseudo-observations. They should not be used as independent evidence of clinical or tract-level predictive accuracy; obtain observed tract outcomes or separately validate predictions at the source geography. The pipeline does not claim real-world validation merely because metrics are calculated.

## Project layout

```text
main.py                 CLI orchestration
src/ingest.py           TIGER/ACS/raster/health ingestion and simulated generator
src/preprocess.py       Missing-value rules, interactions, learned scalers
src/train.py            Temporal CV, model comparison, residual spatial diagnostics
src/index_and_map.py    Frozen score calibration, ranked exports, map and chart
config/real.example.json
tests/test_pipeline.py
```

## Data and implementation references

- [Census B09020 senior household relationships](https://api.census.gov/data/2023/acs/acs5/groups/B09020.html), [B17001 poverty by age](https://api.census.gov/data/2024/acs/acs5/groups/B17001.html), and [B25034 housing age](https://api.census.gov/data/2023/acs/acs5/groups/B25034.html) define the relevant count universes.
- [pygris basic usage](https://walker-data.com/pygris/01-basic-usage/) documents TIGER/Line boundary retrieval.
- [HUD USPS crosswalk documentation](https://www.huduser.gov/portal/datasets/usps_crosswalk.html) explains direction-specific ratios and geography vintages.
- [rasterstats manual](https://pythonhosted.org/rasterstats/manual.html) documents zonal statistics and its requirement that coordinate systems already agree.
- [USGS Landsat surface-temperature product](https://www.usgs.gov/landsat-missions/landsat-collection-2-surface-temperature) documents product preparation and scaling.

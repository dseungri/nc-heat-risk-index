# Real public-data analysis: North Carolina heat and health

Snapshot retrieved: 2026-12-28T19:03:15.845348+00:00. Reproduce offline with `python -m src.analyze_public_data`.

**This is a descriptive analysis of real observations. It is not a validated senior-specific tract risk index.**

## Findings

- The NC county dataset contains **785 of 800 possible county-years** for 2016–2023. The 15 absent records are retained as unknown. There are 93 counties observed in every year.
- Published 2023 county counts sum to **3,694 visits across 99 counties**. This is not a complete statewide total and is not senior-specific.
- Among the same 93 counties observed in all years, reported visits changed **+8.1% from 2022 to 2023**. This comparison controls coverage, not population growth, coding changes, or confounding.
- CDC Tracking returned an **annual statewide age-65+ ED rate of 28.5 per 100,000 seniors in 2023**. It is one state-year observation, not a county or tract outcome panel.
- The tract join places **49,853 estimated seniors (2.9% of matched seniors)** in tracts with at least 10 modeled extreme-heat days in 2023. This combines ACS 2018–2022 populations with 2023 exposure; it is not a count of illnesses.

## Annual county observations

| year | published_counties | unpublished_counties | published_visits_sum | balanced_county_visits_sum |
| --- | --- | --- | --- | --- |
| 2016 | 100 | 0 | 4663 | 4641 |
| 2017 | 96 | 4 | 3397 | 3390 |
| 2018 | 98 | 2 | 4560 | 4544 |
| 2019 | 99 | 1 | 4622 | 4601 |
| 2020 | 97 | 3 | 3080 | 3070 |
| 2021 | 98 | 2 | 2923 | 2907 |
| 2022 | 98 | 2 | 3417 | 3402 |
| 2023 | 99 | 1 | 3694 | 3676 |

`published_visits_sum` sums available counts. `balanced_county_visits_sum` uses the same fully observed counties each year. See [unpublished records](unpublished_county_years.csv).

## Highest published all-age county rates in 2023

| county | ed_visits_all_ages | ed_rate_all_ages_per_100k | pct_seniors |
| --- | --- | --- | --- |
| Martin County | 24.0 | 110.2 | 24.3 |
| Bertie County | 18.0 | 103.0 | 23.9 |
| Sampson County | 61.0 | 103.0 | 18.1 |
| Jones County | 9.0 | 97.3 | 23.2 |
| Richmond County | 38.0 | 88.7 | 17.9 |
| Chowan County | 12.0 | 86.9 | 25.6 |
| Swain County | 12.0 | 85.3 | 19.2 |
| Washington County | 9.0 | 82.5 | 26.0 |
| Anson County | 18.0 | 82.2 | 19.5 |
| Wilson County | 61.0 | 77.6 | 18.9 |

Small counts make rankings unstable; these are not clinical risk tiers. Rates follow the layer's per-100,000 label.

## Cross-county associations

| feature | n_counties | pearson_r | spearman_rho |
| --- | --- | --- | --- |
| mean_tract_extreme_heat_days | 99 | 0.363 | 0.384 |
| pct_seniors | 99 | 0.022 | 0.030 |
| pct_population_below_150pct_poverty | 99 | 0.505 | 0.527 |
| pct_civilian_noninstitutionalized_disabled | 99 | 0.366 | 0.299 |
| pct_households_without_vehicle | 99 | 0.501 | 0.458 |
| svi_state_percentile | 99 | 0.589 | 0.596 |
| diabetes_percent | 99 | 0.638 | 0.643 |
| ckd_percent | 99 | 0.640 | 0.647 |

Pearson r describes linear association; Spearman rho describes rank association. Each uses only counties with both values. Neither establishes causation or an individual senior's risk. Spatial dependence, access to care, reporting, occupational exposure, population structure, and other confounders can affect these patterns. Disease prevalence is age-adjusted for adults 18+, dated 2021; demographic estimates cover 2018–2022.

## Source checks and limitations

- **Rate-unit conflict:** StoryMap prose describes rates per 10,000, but the actual layer labels them per 100,000. Using count/rate to infer population at the 100,000 scale yields a median ratio of **1.000** relative to independent ACS county population estimates (98 comparisons in 2022). That supports the layer scale; the reference populations are not exactly the same vintage. Both the conflict and original labels are preserved.
- **Geographic coverage:** 21,288 heat tract-year records; 2,660 SVI tracts. In 2023, 1 heat tracts lack SVI matches and 0 SVI tracts lack heat matches. Missing demographic values and Census sentinel codes are not zero-filled.
- **Case definition/period:** the county layer says annual ED visits; it supplies no month or age filter. NC weekly surveillance separately uses May–September. We do not equate either with June–August senior visits.
- **Heat exposure:** modeled heat-index exceedance days are distinct from satellite land-surface temperature. The NC StoryMap describes a 95°F maximum heat-index threshold; the raw layer has limited methodological metadata. Verify threshold/product lineage before causal or predictive use.
- **Demographics:** SVI poverty refers to all-age population below 150% of poverty, not seniors below 100%. SVI itself is a general vulnerability index, not a heat-illness prediction. ACS margins of error are not propagated here.
- **CDC access:** a successful senior response is archived with age/year/geography labels. Subsequent anonymous API requests were rate-limited; older geographic discovery endpoints returned disabled responses. No absent outcome values were fabricated.

## What is still needed for the original model

An observed multi-year age-65+, June–August ED count/rate panel with senior denominators and consistent tract geography (or source-geography evaluation), plus historically aligned LST, canopy, impervious surface, senior-alone, senior-poverty, and older-housing predictors. The public observations acquired here do not satisfy that target contract. The original ML pipeline remains available in simulated/local-input modes; it has not been relabeled as validated on these datasets.

## Files

- [Interactive map of real county observations](nc_observed_heat_health_map.html) — download and open in a browser; GitHub does not execute HTML previews.
- [Analysis chart](public_health_analysis.png)
- [Joined county context](county_context_2023.csv), [tract exposure and senior population](tract_exposure_and_seniors_2023.csv), and [machine-readable summary](analysis_summary.json)
- [Source manifest and file hashes](../../data/public/source_manifest.json)

## Public sources

- [NC Climate Impact Compendium: Extreme Heat](https://storymaps.arcgis.com/stories/aef94a8c87fd4cc2ac606f100b673537), with the feature-service endpoints recorded in the manifest.
- [NC heat-health reports and surveillance context](https://www.dph.ncdhhs.gov/programs/epidemiology/occupational-and-environmental-epidemiology/climate-and-your-health/extreme-heat/nc-heat-health-data-and-reports).
- [CDC/ATSDR SVI data](https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html) and [2022 data dictionary](https://www.atsdr.cdc.gov/place-health/media/pdfs/2025/01/SVI2022Documentation.pdf). Suggested attribution: CDC/ATSDR/GRASP, Social Vulnerability Index 2022, North Carolina database, accessed 2026-12-28.
- [CDC Tracking annual senior rate query](https://ephtracking.cdc.gov/apigateway/api/v1/getCoreHolder/439/3/1/37/1/2023/0/0?AgeBandId=5) — use the archived response if the public API is rate-limited.

# Synthetic ML demonstration

These outputs were generated with `python main.py` using seed 42, 160 fictional tract polygons, and synthetic 2018–2024 observations. One zero-population polygon is excluded. They are **not real North Carolina illness-risk predictions**.

- [Interactive demonstration map](nc_heat_risk_map.html) — download and open locally
- [Ranked synthetic index CSV](nc_senior_heat_risk_index.csv)
- [Synthetic index GeoJSON](nc_senior_heat_risk_index.geojson)
- [Feature importance chart](feature_importance.png)
- [Validation report](validation_report.json)

The full local run also creates the fitted model bundle and intermediate panel under `output/`. These are regenerated rather than committed. Real public observations and their descriptive analysis are in [the public-data report](../public-data/README.md).

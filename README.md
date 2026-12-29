# North Carolina Heat Risk

A Python project studying heat-related emergency department visits in North Carolina, with a focus on adults aged 65 and older.

## Results

- [Public-data analysis](reports/public-data/README.md)
- [Charts](reports/public-data/public_health_analysis.png)
- [County map](reports/public-data/nc_observed_heat_health_map.html)
- [Data sources](data/public/source_manifest.json)

The public data include county heat-related ED visits from 2016–2023, tract heat exposure, and CDC demographic estimates. There are 785 published county-year records; 15 are missing. Among the 93 counties with records in every year, reported visits increased 8.1% from 2022 to 2023.

The county health data cover all ages. The available senior-specific observation is a statewide rate for 2023. These data are useful for comparing places, but they do not establish a validated prediction for seniors in individual tracts.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Analyze the downloaded public datasets:

```bash
python -m src.analyze_public_data
```

Run the machine-learning example:

```bash
python main.py
```

This example uses **simulated data and fictional tract boundaries** to test the pipeline. Its scores are not estimates of actual community risk. Results are saved in `output/`; [sample results](reports/simulated-demo/README.md) are included in the repository.

To refresh the public datasets, run `python -m src.public_data`. To use prepared local inputs, follow the [data requirements and methods](docs/methods.md) and edit [the example configuration](config/real.example.json).

Download HTML maps and open them in a browser. GitHub does not display interactive HTML files directly.

## Methods

The pipeline compares Ridge regression and Random Forest, trains on earlier years, and tests on later years. It exports predicted rates, a relative 0–100 index, spatial residual checks, and maps. A score of 80 is not an 80% probability of illness.

## Tests

```bash
python -m pytest -q
```

Sources include NC DHHS, the NC Climate Impact Compendium, CDC Tracking, and CDC/ATSDR SVI. Download links, dates, and file checksums are recorded with the data.

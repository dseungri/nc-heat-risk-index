"""Run the NC senior heat-risk pipeline; default to a clearly labeled demo."""
from __future__ import annotations

import argparse
import importlib.metadata
import logging
from pathlib import Path

from src.ingest import generate_synthetic_data, load_real_data
from src.preprocess import prepare_panel
from src.train import train_models
from src.index_and_map import export_outputs


def parser() -> argparse.ArgumentParser:
    """CLI configuration for data mode, temporal holdout, and output paths."""
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    cli.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    cli.add_argument("--config", type=Path, help="Real-data JSON manifest")
    cli.add_argument("--output-dir", type=Path, default=Path("output"))
    cli.add_argument("--n-tracts", type=int, default=160, help="Synthetic polygons")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--train-end", type=int, default=2022)
    cli.add_argument("--test-start", type=int, default=2023)
    cli.add_argument("--test-end", type=int, default=2024)
    cli.add_argument("--map-year", type=int, help="Defaults to most recent feature year")
    cli.add_argument("--n-jobs", type=int, default=1, help="Parallel CV/permutation workers; -1 uses all CPUs")
    cli.add_argument("--permutations", type=int, default=999, help="Moran permutation count")
    cli.add_argument("--quick", action="store_true", help="Smaller RF grid and five importance repeats")
    cli.add_argument("--keep-uninhabited", action="store_true", help="Retain zero-population rows and impute predictors")
    return cli


def main(argv: list[str] | None = None) -> dict:
    """Execute ingestion through export and return the validation report."""
    cli = parser()
    args = cli.parse_args(argv)
    if args.mode == "real" and args.config is None:
        cli.error("--mode real requires --config; missing inputs never trigger synthetic fallback")
    if args.mode == "synthetic" and args.config is not None:
        cli.error("--config requires --mode real")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.info("Starting %s pipeline", args.mode)
    if args.mode == "synthetic":
        tracts, panel, metadata = generate_synthetic_data(args.n_tracts, seed=args.seed)
    else:
        tracts, panel, metadata = load_real_data(args.config)
    panel, quality = prepare_panel(panel, drop_uninhabited=not args.keep_uninhabited)
    metadata["data_quality"] = quality
    metadata["software_versions"] = {name: importlib.metadata.version(name) for name in [
        "numpy", "pandas", "geopandas", "rasterio", "rasterstats", "scikit-learn", "esda", "libpysal", "folium"]}
    logging.info("Prepared %s tract-year rows; training through %s, testing %s–%s",
                 len(panel), args.train_end, args.test_start, args.test_end)
    result = train_models(panel, tracts, train_end=args.train_end, test_start=args.test_start,
                          test_end=args.test_end, seed=args.seed, n_jobs=args.n_jobs,
                          permutations=args.permutations, quick=args.quick)
    report = export_outputs(tracts, panel, result, args.output_dir, metadata, args.map_year)
    for name, info in report["models"].items():
        score = info["test"]
        logging.info("%s: CV RMSE %.2f | test R² %s, RMSE %.2f, MAE %.2f", name,
                     info["cv_rmse"], score["r2"], score["rmse"], score["mae"])
    logging.info("Selected %s using training CV. Outputs: %s", result.model_name, args.output_dir.resolve())
    logging.info(metadata["validation_scope"])
    return report


if __name__ == "__main__":
    main()

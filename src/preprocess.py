"""Deterministic feature engineering and training-only learned preprocessing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

BASE_FEATURES = ["lst_c", "pct_impervious", "pct_tree_canopy", "pct_seniors",
                 "pct_seniors_living_alone", "pct_seniors_below_poverty",
                 "pct_housing_pre1980"]
FEATURES = [*BASE_FEATURES, "lst_x_senior_poverty"]
TARGET = "ed_rate"


def prepare_panel(panel: pd.DataFrame, *, drop_uninhabited: bool = True) -> tuple[pd.DataFrame, dict]:
    """Clean features without learning statistics or filling missing outcomes.

    Unknown population is retained; confirmed zero population or zero seniors
    is excluded by default. Missing predictors are imputed inside model folds.
    """
    frame = panel.copy()
    required = ["GEOID", "year", "population", "senior_population", TARGET, *BASE_FEATURES]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing panel columns: {sorted(missing)}")
    if frame.duplicated(["GEOID", "year"]).any():
        raise ValueError("Panel must have one record per tract/year.")
    numeric_year = pd.to_numeric(frame.year, errors="raise")
    if not np.isfinite(numeric_year).all() or (numeric_year % 1 != 0).any():
        raise ValueError("Panel years must be finite integers.")
    frame["year"] = numeric_year.astype(int)
    for col in [*BASE_FEATURES, "population", "senior_population", TARGET]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if col != "lst_c":
            frame[col] = frame[col].mask(frame[col] < 0)
        if col.startswith("pct_"):
            frame[col] = frame[col].mask(frame[col] > 100)
    # Broad physical bounds reject common unscaled Landsat/sentinel values.
    frame["lst_c"] = frame.lst_c.where(frame.lst_c.between(-50, 90))
    zero = (frame.population == 0) | (frame.senior_population == 0)
    report = {"input_rows": len(frame), "excluded_zero_population_rows": int(zero.sum()) if drop_uninhabited else 0,
              "unknown_population_rows": int((frame.population.isna() | frame.senior_population.isna()).sum())}
    if drop_uninhabited:
        frame = frame.loc[~zero].copy()
    frame["lst_x_senior_poverty"] = frame.lst_c * frame.pct_seniors_below_poverty / 100
    frame["missing_feature_count"] = frame[FEATURES].isna().sum(axis=1)
    report["missing_predictors"] = {k: int(v) for k, v in frame[FEATURES].isna().sum().items()}
    report["missing_outcomes_not_imputed"] = int(frame[TARGET].isna().sum())
    return frame.sort_values(["year", "GEOID"]).reset_index(drop=True), report


def make_preprocessor(scaling: str | None = None) -> Pipeline:
    """Construct an unfitted median-imputation/scaling pipeline."""
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scaling == "standard":
        steps.append(("scaler", StandardScaler()))
    elif scaling == "minmax":
        steps.append(("scaler", MinMaxScaler(clip=True)))
    elif scaling is not None:
        raise ValueError(f"Unknown scaling: {scaling}")
    return Pipeline(steps)

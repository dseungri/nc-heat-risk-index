"""Year-blocked model selection, untouched temporal evaluation, and Moran's I."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from .preprocess import FEATURES, TARGET, make_preprocessor


@dataclass
class TrainingResult:
    """Fitted winner and all evidence required to reproduce its evaluation."""
    model: Pipeline
    model_name: str
    report: dict[str, Any]
    test_predictions: pd.DataFrame
    importance: pd.DataFrame
    train: pd.DataFrame


def temporal_folds(years: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding annual folds: at least two prior years, then one validation year.

    Unlike row-wise TimeSeriesSplit, entire annual spatial panels stay together.
    """
    values = np.asarray(years)
    unique = np.sort(np.unique(values))
    if len(unique) < 3:
        raise ValueError("At least three labeled training years are required for temporal CV.")
    return [(np.flatnonzero(values < year), np.flatnonzero(values == year)) for year in unique[2:]]


def predict_rates(model: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """Use identical nonnegative prediction semantics in CV, tests, and exports."""
    return np.maximum(0, model.predict(frame[FEATURES]))


def negative_rmse(estimator: Pipeline, x: pd.DataFrame, y: pd.Series) -> float:
    """GridSearchCV scorer including the rate floor used in production."""
    return -float(np.sqrt(mean_squared_error(y, np.maximum(0, estimator.predict(x)))))


def regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict:
    """Metrics in original rate units; R² is undefined for constant outcomes."""
    return {"n": len(actual), "r2": float(r2_score(actual, predicted)) if len(actual) > 1 and np.var(actual) > 0 else None,
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "mae": float(mean_absolute_error(actual, predicted))}


def residual_morans_i(tracts: gpd.GeoDataFrame, predictions: pd.DataFrame,
                      permutations: int = 999, seed: int = 42) -> list[dict]:
    """Compute global Moran's I separately per year, never stack duplicate polygons.

    Queen contiguity is row-standardized; isolated tracts are explicitly excluded.
    p_sim is ESDA's permutation pseudo-p, not a two-sided confirmatory test.
    """
    from esda import Moran
    from libpysal.weights import Queen

    records = []
    for year, annual in predictions.groupby("year"):
        spatial = tracts.merge(annual[["GEOID", "residual"]], on="GEOID", validate="one_to_one").sort_values("GEOID")
        record: dict[str, Any] = {"year": int(year), "n": len(spatial), "weights": "row-standardized Queen",
                                  "permutations": permutations, "excluded_islands": []}
        if len(spatial) < 4 or np.var(spatial.residual) < 1e-12:
            records.append({**record, "status": "undefined: too few tracts or constant residuals"})
            continue
        weights = Queen.from_dataframe(spatial, ids=spatial.GEOID.tolist(), silence_warnings=True)
        record["excluded_islands"] = list(weights.islands)
        if weights.islands:
            spatial = spatial[~spatial.GEOID.isin(weights.islands)]
            if len(spatial) < 4 or np.var(spatial.residual) < 1e-12:
                records.append({**record, "status": "undefined after excluding islands"})
                continue
            weights = Queen.from_dataframe(spatial, ids=spatial.GEOID.tolist(), silence_warnings=True)
        weights.transform = "r"
        # ESDA's Moran uses NumPy's legacy RNG; restore its state for callers.
        state = np.random.get_state()
        try:
            np.random.seed(seed + int(year))
            moran = Moran(spatial.residual.to_numpy(), weights, permutations=permutations)
        finally:
            np.random.set_state(state)
        records.append({**record, "status": "ok", "n_used": len(spatial), "I": float(moran.I),
                        "expected_I": float(moran.EI), "p_sim": float(moran.p_sim),
                        "interpretation": "Exploratory permutation pseudo-p; annual tests are not multiplicity-adjusted."})
    return records


def train_models(panel: pd.DataFrame, tracts: gpd.GeoDataFrame, *, train_end: int = 2022,
                 test_start: int = 2023, test_end: int = 2024, seed: int = 42,
                 n_jobs: int = 1, permutations: int = 999, quick: bool = False) -> TrainingResult:
    """Tune Ridge and RF on training years; choose by CV RMSE, then evaluate.

    Test outcomes never select hyperparameters or the winning model. The fitted
    winner remains trained on the training period, preserving map/test lineage.
    """
    if not train_end < test_start <= test_end or permutations < 1:
        raise ValueError("Require train_end < test_start <= test_end and positive permutations.")
    train = panel[(panel.year <= train_end) & panel[TARGET].notna()].copy().reset_index(drop=True)
    test = panel[panel.year.between(test_start, test_end) & panel[TARGET].notna()].copy().reset_index(drop=True)
    missing_years = set(range(test_start, test_end + 1)) - set(test.year.unique())
    if train.empty or test.empty or missing_years:
        raise ValueError(f"Need labeled training data and every test year; missing test years: {sorted(missing_years)}")
    folds = temporal_folds(train.year)
    for fit, _ in folds:
        empty = train.iloc[fit][FEATURES].isna().all()
        if empty.any():
            raise ValueError(f"Training fold has entirely missing predictors: {empty.index[empty].tolist()}")
    candidates = {
        "ridge": (Ridge(), {"model__alpha": [0.1, 1.0, 10.0, 100.0]}, "standard"),
        "random_forest": (RandomForestRegressor(random_state=seed, n_jobs=1), {
            "model__n_estimators": [60] if quick else [200],
            "model__max_depth": [None, 12],
            "model__min_samples_leaf": [2, 6],
            "model__max_features": [1.0] if quick else [0.7, 1.0],
        }, None),
    }
    searches = {}
    report: dict[str, Any] = {
        "selection_rule": "Lowest mean expanding-year CV RMSE on training years only",
        "train_years": sorted(int(y) for y in train.year.unique()),
        "test_years": sorted(int(y) for y in test.year.unique()),
        "n_train": len(train), "n_test": len(test), "seed": seed,
        "test_outcomes_missing": int(panel.loc[panel.year.between(test_start, test_end), TARGET].isna().sum()),
        "cv_folds": [{"train_years": sorted(int(y) for y in train.iloc[a].year.unique()),
                       "validation_years": sorted(int(y) for y in train.iloc[b].year.unique())} for a, b in folds],
        "models": {},
        "target_is_proxy": bool(panel.get("target_is_proxy", pd.Series(False)).any()),
        "limitations": ["A temporal split tests later summers in the same geography, not unseen regions.",
                        "Contemporaneous summer LST supports retrospective estimation, not preseason forecasting.",
                        "An index score is relative model output, not a probability or clinical threshold.",
                        "No uncertainty interval or ACS margin-of-error propagation is implemented."],
    }
    if report["target_is_proxy"]:
        report["limitations"].append("County/ZIP targets are interpolated proxies: tract metrics and residual p-values are descriptive and cannot validate tract-level illness risk.")
    for name, (estimator, grid, scaling) in candidates.items():
        pipeline = Pipeline([("preprocess", make_preprocessor(scaling)), ("model", estimator)])
        search = GridSearchCV(pipeline, grid, scoring=negative_rmse, cv=folds,
                              n_jobs=n_jobs, refit=True, error_score="raise")
        search.fit(train[FEATURES], train[TARGET])
        searches[name] = search
    winner = min(searches, key=lambda name: -searches[name].best_score_)
    for name, search in searches.items():
        predicted = predict_rates(search.best_estimator_, test)
        annual = {str(year): regression_metrics(part[TARGET], predicted[part.index])
                  for year, part in test.groupby("year")}
        report["models"][name] = {"cv_rmse": float(-search.best_score_),
                                  "best_parameters": search.best_params_,
                                  "test": regression_metrics(test[TARGET], predicted), "test_by_year": annual}
    model = searches[winner].best_estimator_
    predictions = test[["GEOID", "year", TARGET]].copy()
    predictions["predicted_ed_rate"] = predict_rates(model, test)
    predictions["residual"] = predictions[TARGET] - predictions.predicted_ed_rate
    report["selected_model"] = winner
    report["morans_i"] = residual_morans_i(tracts, predictions, permutations, seed)
    # Held-out importance is diagnostic only and never used for feature selection.
    importance = permutation_importance(model, test[FEATURES], test[TARGET],
                                        scoring=negative_rmse, n_repeats=5 if quick else 15,
                                        random_state=seed, n_jobs=n_jobs)
    importance_frame = pd.DataFrame({"feature": FEATURES, "importance": importance.importances_mean,
                                     "std": importance.importances_std}).sort_values("importance", ascending=False)
    report["importance_method"] = "Held-out permutation increase in RMSE; correlated features share importance."
    return TrainingResult(model, winner, report, predictions, importance_frame, train)

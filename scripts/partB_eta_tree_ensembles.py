"""
Part B Stage 1 - task 5: tree ensembles (Random Forest and XGBoost).

Uses the single ETA validation split from ``features.eta_validation_split``
(80/20 random split, random_state=42, no stratification). The feature step is
the assignment-required ``FunctionTransformer(build_features,
kw_args={"freq_counts": freq_counts})`` carrying the frozen training restaurant
frequency dictionary. Preprocessing (median imputation, numeric scaling,
one-hot encoding with ``drop=None`` for trees) is fitted exclusively on the 80%
fitting partition and applied to the 20% validation partition.

The test set is never used. No model artefact is written.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from features import (  # noqa: E402
    eta_validation_split,
    make_feature_step,
    make_preprocessor,
    restaurant_frequency_counts,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TARGET = "delivery_time_min"

RF_PARAMS = {
    "n_estimators": 200,
    "min_samples_leaf": 10,
    "bootstrap": True,
    "oob_score": True,
    "random_state": 42,
    "n_jobs": -1,
}

XGB_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 6,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "early_stopping_rounds": 30,
    "random_state": 42,
    "tree_method": "hist",
}


def rmse(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def make_tree_pipeline(model: object, freq_counts: dict) -> Pipeline:
    """Tree pipeline: build_features -> tree preprocessing (full one-hot) -> model."""
    return Pipeline(
        steps=[
            ("features", make_feature_step(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=False)),
            ("model", model),
        ]
    )


def fit_preprocessor_only(train_part: pd.DataFrame, freq_counts: dict):
    """Fit feature+preprocess on the 80% partition only; return fitted steps."""
    feature_step = make_feature_step(freq_counts)
    preprocessor = make_preprocessor(drop_first=False)
    train_features = feature_step.transform(train_part)
    preprocessor.fit(train_features)
    return feature_step, preprocessor


def transform_with_fitted(
    feature_step, preprocessor, frame: pd.DataFrame
) -> tuple[np.ndarray, list[str]]:
    features = feature_step.transform(frame)
    transformed = preprocessor.transform(features)
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    return np.asarray(dense, dtype=float), names


def run_random_forest(
    train_part: pd.DataFrame,
    validation_part: pd.DataFrame,
    freq_counts: dict,
) -> dict:
    pipeline = make_tree_pipeline(RandomForestRegressor(**RF_PARAMS), freq_counts)
    pipeline.fit(train_part, train_part[TARGET])

    val_pred = pipeline.predict(validation_part)
    val_rmse = rmse(validation_part[TARGET], val_pred)
    val_r2 = float(r2_score(validation_part[TARGET], val_pred))

    model = pipeline.named_steps["model"]
    oob_r2 = float(model.oob_score_)

    preprocessor = pipeline.named_steps["preprocess"]
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

    impurity = pd.DataFrame(
        {"feature": feature_names, "importance": np.asarray(model.feature_importances_, dtype=float)}
    ).sort_values("importance", ascending=False, kind="mergesort").reset_index(drop=True)

    # Permutation importance on the transformed validation dataset.
    X_val, val_names = transform_with_fitted(
        pipeline.named_steps["features"], preprocessor, validation_part
    )
    assert val_names == feature_names
    perm = permutation_importance(
        model,
        X_val,
        validation_part[TARGET].to_numpy(),
        n_repeats=10,
        random_state=42,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    permutation = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": np.asarray(perm.importances_mean, dtype=float),
            "importance_std": np.asarray(perm.importances_std, dtype=float),
        }
    ).sort_values("importance_mean", ascending=False, kind="mergesort").reset_index(drop=True)

    return {
        "pipeline": pipeline,
        "oob_r2": oob_r2,
        "val_r2": val_r2,
        "val_rmse": val_rmse,
        "feature_names": feature_names,
        "impurity_importance": impurity,
        "permutation_importance": permutation,
        "val_predictions": val_pred,
    }


def run_xgboost(
    train_part: pd.DataFrame,
    validation_part: pd.DataFrame,
    freq_counts: dict,
) -> dict:
    # Fit preprocessing exclusively on the 80% fitting partition.
    feature_step, preprocessor = fit_preprocessor_only(train_part, freq_counts)
    X_train, train_names = transform_with_fitted(feature_step, preprocessor, train_part)
    X_val, val_names = transform_with_fitted(feature_step, preprocessor, validation_part)
    assert train_names == val_names
    assert X_train.shape[1] == X_val.shape[1]

    model = XGBRegressor(**XGB_PARAMS)
    model.fit(
        X_train,
        train_part[TARGET].to_numpy(),
        eval_set=[(X_val, validation_part[TARGET].to_numpy())],
        verbose=False,
    )

    val_pred = np.asarray(model.predict(X_val), dtype=float)
    val_rmse = rmse(validation_part[TARGET].to_numpy(), val_pred)
    val_r2 = float(r2_score(validation_part[TARGET].to_numpy(), val_pred))

    best_iteration = int(model.best_iteration)
    best_score = float(model.best_score)

    return {
        "model": model,
        "feature_names": train_names,
        "best_iteration": best_iteration,
        "best_score": best_score,
        "val_rmse": val_rmse,
        "val_r2": val_r2,
        "val_predictions": val_pred,
        "X_val": X_val,
    }


def format_top_table(df: pd.DataFrame, value_col: str, n: int = 5) -> pd.DataFrame:
    return df.head(n)[["feature", value_col]].copy()


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    freq_counts = restaurant_frequency_counts(train)
    train_part, validation_part = eta_validation_split(train)

    print("Part B Stage 1 - task 5: tree ensembles")
    print(f"  training rows (total)      : {len(train)}")
    print(f"  fitting rows (80%)         : {len(train_part)}")
    print(f"  validation rows (20%)      : {len(validation_part)}")
    print(f"  distinct restaurants       : {len(freq_counts)}")
    print()

    rf = run_random_forest(train_part, validation_part, freq_counts)
    print("RandomForestRegressor")
    print(f"  params                     : {RF_PARAMS}")
    print(f"  OOB R^2                    : {rf['oob_r2']:.6f}")
    print(f"  validation R^2             : {rf['val_r2']:.6f}")
    print(f"  validation RMSE            : {rf['val_rmse']:.6f} minutes")
    print("  top 5 impurity importances :")
    for _, row in rf["impurity_importance"].head(5).iterrows():
        print(f"    {row['feature']}: {row['importance']:.6f}")
    print("  top 5 permutation importances (neg RMSE, 10 repeats):")
    for _, row in rf["permutation_importance"].head(5).iterrows():
        print(
            f"    {row['feature']}: mean={row['importance_mean']:.6f}, std={row['importance_std']:.6f}"
        )
    print()

    xgb = run_xgboost(train_part, validation_part, freq_counts)
    print("XGBRegressor")
    print(f"  params                     : {XGB_PARAMS}")
    print(f"  best_iteration             : {xgb['best_iteration']}")
    print(f"  best_score (val RMSE)      : {xgb['best_score']:.6f}")
    print(f"  validation RMSE            : {xgb['val_rmse']:.6f} minutes")
    print(f"  validation R^2             : {xgb['val_r2']:.6f}")


if __name__ == "__main__":
    main()

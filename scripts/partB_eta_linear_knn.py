"""
Part B Stage 1 - task 3: linear regression and k-nearest neighbours.

Both models use the same first pipeline step, ``build_features``, with the
training-only restaurant frequency dictionary passed through ``kw_args``. The
preprocessing (median imputation, scaling, one-hot encoding with
``drop="first"``) is fitted inside each training split/fold only.

The test set is never read in this script. Model comparison and the KNN choice
use only the Part A training set and the single 80/20 ETA validation split.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    dropped_baseline_categories,
    eta_validation_split,
    make_feature_step,
    make_preprocessor,
    restaurant_frequency_counts,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TARGET = "delivery_time_min"
ODD_K_VALUES = list(range(3, 32, 2))
CV_FOLDS = 5
CV_RANDOM_STATE = 42


def rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    """Root mean squared error in minutes."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def make_model_pipeline(
    model: object, freq_counts: dict, drop_first: bool = True
) -> Pipeline:
    """
    Build the full pipeline: build_features -> preprocessing -> model.

    ``build_features`` is the first step, wrapped as the assignment-required
    FunctionTransformer carrying the training-set ``freq_counts`` in ``kw_args``.
    """
    return Pipeline(
        steps=[
            ("features", make_feature_step(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=drop_first)),
            ("model", model),
        ]
    )


def coefficient_frame(pipeline: Pipeline) -> pd.DataFrame:
    """
    Return one row per encoded model coefficient with readable names.

    Numeric coefficients are on the standardised scale, so ``per_unit_min``
    converts each one back to a change per raw unit (for example per km).
    Categorical coefficients are differences from the dropped baseline
    category named in ``baseline``.
    """
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    names = list(preprocessor.get_feature_names_out())
    coefficients = np.asarray(model.coef_, dtype=float)

    scaler = preprocessor.named_transformers_["num"].named_steps["scale"]
    scales = {
        feature: float(scale)
        for feature, scale in zip(NUMERIC_FEATURES, scaler.scale_, strict=True)
    }

    baselines = dropped_baseline_categories(preprocessor)
    encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    categorical_meta: dict[str, tuple[str, str, str]] = {}
    for variable, categories in zip(
        CATEGORICAL_FEATURES, encoder.categories_, strict=True
    ):
        for category in categories[1:]:  # the first category is dropped
            categorical_meta[f"cat__{variable}_{category}"] = (
                variable,
                str(category),
                baselines.get(variable, ""),
            )

    rows: list[dict[str, object]] = []
    for name, coefficient in zip(names, coefficients, strict=True):
        if name.startswith("num__"):
            feature = name[len("num__") :]
            scale = scales[feature]
            rows.append(
                {
                    "feature": feature,
                    "kind": "numeric",
                    "coefficient": float(coefficient),
                    "per_unit_min": float(coefficient / scale),
                    "scale": scale,
                    "baseline": "",
                }
            )
        else:
            variable, category, baseline = categorical_meta[name]
            rows.append(
                {
                    "feature": f"{variable}={category}",
                    "kind": "categorical",
                    "coefficient": float(coefficient),
                    "per_unit_min": np.nan,
                    "scale": np.nan,
                    "baseline": baseline,
                }
            )

    return pd.DataFrame(rows)


def interpret_coefficient(row: pd.Series) -> str:
    """Explain one coefficient in minutes."""
    if row["kind"] == "numeric":
        return (
            f"1 SD higher {row['feature']} changes the ETA by "
            f"{row['coefficient']:+.3f} min (1 SD = {row['scale']:.3f}; "
            f"equivalent to {row['per_unit_min']:+.3f} min per raw unit)."
        )
    return (
        f"{row['feature']} differs by {row['coefficient']:+.3f} min from the "
        f"baseline category '{row['baseline']}'."
    )


def run_linear_regression(
    train: pd.DataFrame, freq_counts: dict
) -> tuple[Pipeline, float, float, pd.DataFrame]:
    """
    Fit linear regression on the 80% part and report train/validation RMSE.

    ``freq_counts`` is the assignment-prescribed training-set frequency
    dictionary computed once from ``data/train.csv``.
    """
    train_part, validation_part = eta_validation_split(train)

    pipeline = make_model_pipeline(LinearRegression(), freq_counts=freq_counts)
    pipeline.fit(train_part, train_part[TARGET])

    train_rmse = rmse(train_part[TARGET], pipeline.predict(train_part))
    validation_rmse = rmse(
        validation_part[TARGET], pipeline.predict(validation_part)
    )

    table = coefficient_frame(pipeline)
    table = table.reindex(
        table["coefficient"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)
    return pipeline, train_rmse, validation_rmse, table


def run_knn_cv(
    train: pd.DataFrame,
    freq_counts: dict,
    k_values: list[int] | None = None,
    cv_folds: int = CV_FOLDS,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Cross-validate KNeighborsRegressor for every odd k on the training set.

    Scoring is negative root mean squared error; the returned table reports the
    mean and standard deviation of the five fold RMSEs. ``freq_counts`` is the
    assignment-prescribed training-set dictionary (no target), carried into each
    pipeline via FunctionTransformer kw_args.
    """
    if k_values is None:
        k_values = ODD_K_VALUES

    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=CV_RANDOM_STATE)
    y = train[TARGET]

    rows: list[dict[str, float]] = []
    for k in k_values:
        pipeline = make_model_pipeline(
            KNeighborsRegressor(n_neighbors=k, n_jobs=-1), freq_counts
        )
        scores = cross_val_score(
            pipeline,
            train,
            y,
            cv=cv,
            scoring="neg_root_mean_squared_error",
        )
        fold_rmse = -np.asarray(scores, dtype=float)
        rows.append(
            {
                "k": float(k),
                "mean_cv_rmse": float(fold_rmse.mean()),
                "std_cv_rmse": float(fold_rmse.std()),
            }
        )

    table = pd.DataFrame(rows)
    best = table.loc[table["mean_cv_rmse"].idxmin()]
    return table, best


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    # Assignment-required: compute once from the full Part A training set.
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    print("Part B Stage 1 - task 3: linear regression")
    print(f"  training rows        : {len(train)}")
    print(f"  distinct restaurants : {len(freq_counts)}")

    _, train_rmse, validation_rmse, coefficients = run_linear_regression(
        train, freq_counts
    )
    print(f"  training RMSE        : {train_rmse:.6f} minutes")
    print(f"  validation RMSE      : {validation_rmse:.6f} minutes")
    print("\n  Three largest coefficients by absolute magnitude:")
    for _, row in coefficients.head(3).iterrows():
        print(f"    {row['feature']}: {row['coefficient']:+.6f} min")
        print(f"      {interpret_coefficient(row)}")

    print("\nPart B Stage 1 - task 3: KNN 5-fold cross-validation")
    knn_table, best = run_knn_cv(train, freq_counts)
    print(
        knn_table.to_string(
            index=False,
            formatters={
                "k": "{:.0f}".format,
                "mean_cv_rmse": "{:.6f}".format,
                "std_cv_rmse": "{:.6f}".format,
            },
        )
    )
    print(
        f"\n  selected k           : {int(best['k'])} "
        f"(mean CV RMSE {best['mean_cv_rmse']:.6f} minutes)"
    )


if __name__ == "__main__":
    main()

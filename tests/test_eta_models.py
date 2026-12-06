"""
Focused checks for Part B Stage 1 task 3 (linear regression and KNN).

Run with the project virtual environment:

    .venv\\Scripts\\python.exe tests\\test_eta_models.py

Functions are named ``test_*`` so pytest can collect them later; ``main`` runs
the assertions directly with no third-party test dependency.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from features import (  # noqa: E402
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
    eta_validation_split,
)

import partB_eta_linear_knn as eta  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TARGET = "delivery_time_min"
SMALL_TRAIN = pd.read_csv(TRAIN_PATH).head(300).reset_index(drop=True)


def _freq_counts(frame: pd.DataFrame) -> dict:
    return frame["restaurant_id"].value_counts().to_dict()


def test_both_pipelines_execute() -> None:
    freq_counts = _freq_counts(SMALL_TRAIN)
    train_part, validation_part = eta_validation_split(SMALL_TRAIN)

    for model in (LinearRegression(), KNeighborsRegressor(n_neighbors=3)):
        pipeline = eta.make_model_pipeline(model, freq_counts)
        pipeline.fit(train_part, train_part[TARGET])
        predictions = pipeline.predict(validation_part)
        assert predictions.shape == (len(validation_part),)
        assert np.isfinite(predictions).all()

    # build_features really is the first pipeline step.
    assert next(iter(eta.make_model_pipeline(LinearRegression(), freq_counts).steps))[0] == "features"


def test_no_target_leakage_in_model_features() -> None:
    leaky_columns = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier",
    }
    assert set(FEATURE_COLUMNS).isdisjoint(leaky_columns)

    freq_counts = _freq_counts(SMALL_TRAIN)
    pipeline = eta.make_model_pipeline(LinearRegression(), freq_counts)
    train_part, _ = eta_validation_split(SMALL_TRAIN)
    pipeline.fit(train_part, train_part[TARGET])

    encoded_names = set(pipeline.named_steps["preprocess"].get_feature_names_out())
    for column in leaky_columns:
        assert not any(name.endswith(column) for name in encoded_names)


def test_preprocessing_fitted_on_training_part_only() -> None:
    freq_counts = _freq_counts(SMALL_TRAIN)
    train_part, validation_part = eta_validation_split(SMALL_TRAIN)

    pipeline = eta.make_model_pipeline(LinearRegression(), freq_counts)
    pipeline.fit(train_part, train_part[TARGET])

    preprocessor = pipeline.named_steps["preprocess"]
    scaler = preprocessor.named_transformers_["num"].named_steps["scale"]

    train_numeric = build_features(train_part, freq_counts)[NUMERIC_FEATURES]
    expected_mean = SimpleImputer(strategy="median").fit_transform(
        train_numeric
    ).mean(axis=0)
    np.testing.assert_allclose(scaler.mean_, expected_mean, rtol=0, atol=1e-12)

    # The validation rows must not influence the fitted scaling statistics.
    combined_numeric = build_features(
        pd.concat([train_part, validation_part]), freq_counts
    )[NUMERIC_FEATURES]
    combined_mean = SimpleImputer(strategy="median").fit_transform(
        combined_numeric
    ).mean(axis=0)
    assert not np.allclose(scaler.mean_, combined_mean)


def test_knn_evaluates_every_required_k() -> None:
    assert eta.CV_FOLDS == 5
    assert eta.CV_RANDOM_STATE == 42
    assert eta.ODD_K_VALUES == list(range(3, 32, 2))

    table, best = eta.run_knn_cv(
        SMALL_TRAIN,
        _freq_counts(SMALL_TRAIN),
        k_values=eta.ODD_K_VALUES,
        cv_folds=eta.CV_FOLDS,
    )

    assert table["k"].tolist() == [float(k) for k in eta.ODD_K_VALUES]
    assert len(table) == 15
    assert np.isfinite(table["mean_cv_rmse"]).all()
    assert int(best["k"]) in eta.ODD_K_VALUES


def test_functiontransformer_pipeline_preserves_freq_counts_and_serializes() -> None:
    """
    Assignment-required structure: FunctionTransformer first step carrying the
    training-set freq_counts through kw_args, preserved by joblib save/load.
    """
    import joblib
    import tempfile
    from sklearn.preprocessing import FunctionTransformer

    freq_counts = _freq_counts(SMALL_TRAIN)
    pipeline = eta.make_model_pipeline(LinearRegression(), freq_counts)

    assert isinstance(pipeline.steps[0][1], FunctionTransformer)
    assert pipeline.steps[0][0] == "features"
    assert pipeline.steps[0][1].kw_args["freq_counts"] == freq_counts

    train_part, validation_part = eta_validation_split(SMALL_TRAIN)
    pipeline.fit(train_part, train_part[TARGET])
    pred_before = pipeline.predict(validation_part.head(5))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "eta.joblib"
        joblib.dump(pipeline, path)
        loaded = joblib.load(path)

    assert isinstance(loaded.steps[0][1], FunctionTransformer)
    assert loaded.steps[0][1].kw_args["freq_counts"] == freq_counts
    pred_after = loaded.predict(validation_part.head(5))
    np.testing.assert_allclose(pred_after, pred_before, rtol=0, atol=1e-9)

    # Unseen restaurant IDs must map to zero frequency.
    unseen = validation_part.head(1).copy()
    unseen["restaurant_id"] = 999999
    features = build_features(unseen, freq_counts)
    assert float(features["restaurant_freq"].iloc[0]) == 0.0
    unseen_pred = loaded.predict(unseen)
    assert np.isfinite(unseen_pred).all()

    # Predictions work on five real test rows with no missing model inputs.
    full_train = pd.read_csv(TRAIN_PATH)
    full_test = pd.read_csv(REPO_ROOT / "data" / "test.csv")
    full_counts = full_train["restaurant_id"].value_counts().to_dict()
    full_pipe = eta.make_model_pipeline(LinearRegression(), full_counts)
    full_pipe.fit(full_train, full_train[TARGET])
    needed = [
        "restaurant_id", "order_ts", "city", "items", "order_value_inr",
        "distance_km", "prep_time_min", "rider_load", "weather",
        "payment_mode", "promo_used",
    ]
    sample = full_test.dropna(subset=needed).head(5)
    preds = full_pipe.predict(sample)
    assert len(preds) == 5
    assert np.isfinite(preds).all()


def test_results_are_reproducible() -> None:
    freq_counts = _freq_counts(SMALL_TRAIN)
    split_a = eta_validation_split(SMALL_TRAIN)
    split_b = eta_validation_split(SMALL_TRAIN)
    pd.testing.assert_frame_equal(split_a[0], split_b[0])
    pd.testing.assert_frame_equal(split_a[1], split_b[1])

    train_part, _ = split_a
    fit_a = eta.make_model_pipeline(LinearRegression(), freq_counts)
    fit_b = eta.make_model_pipeline(LinearRegression(), freq_counts)
    fit_a.fit(train_part, train_part[TARGET])
    fit_b.fit(train_part, train_part[TARGET])
    np.testing.assert_array_equal(
        fit_a.named_steps["model"].coef_,
        fit_b.named_steps["model"].coef_,
    )

    table_a, _ = eta.run_knn_cv(SMALL_TRAIN, freq_counts, k_values=[3, 5, 7], cv_folds=3)
    table_b, _ = eta.run_knn_cv(SMALL_TRAIN, freq_counts, k_values=[3, 5, 7], cv_folds=3)
    pd.testing.assert_frame_equal(table_a, table_b)


def main() -> None:
    checks = [
        test_both_pipelines_execute,
        test_no_target_leakage_in_model_features,
        test_preprocessing_fitted_on_training_part_only,
        test_knn_evaluates_every_required_k,
        test_functiontransformer_pipeline_preserves_freq_counts_and_serializes,
        test_results_are_reproducible,
    ]
    for check in checks:
        check()
        print(f"PASS {check.__name__}")
    print(f"\nAll {len(checks)} Stage 1 task 3 model checks passed.")


if __name__ == "__main__":
    main()

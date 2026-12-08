"""
Focused checks for Part B Stage 1 task 5 (Random Forest and XGBoost).

Run with the project virtual environment:

    .venv\\Scripts\\python.exe tests\\test_eta_tree_ensembles.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from features import (  # noqa: E402
    build_features,
    eta_validation_split,
    make_preprocessor,
    restaurant_frequency_counts,
)

import partB_eta_tree_ensembles as trees  # noqa: E402
import partB_eta_linear_knn as lin  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TARGET = "delivery_time_min"
TRAIN = pd.read_csv(TRAIN_PATH)
SMALL = TRAIN.head(400).reset_index(drop=True)


def _freq(frame: pd.DataFrame) -> dict:
    return frame["restaurant_id"].value_counts().to_dict()


def test_validation_split_reproducible_and_reused() -> None:
    a1, b1 = eta_validation_split(TRAIN)
    a2, b2 = eta_validation_split(TRAIN)
    pd.testing.assert_frame_equal(a1, a2)
    pd.testing.assert_frame_equal(b1, b2)
    # Consistent with existing Task 3 usage
    t3_a, t3_b = lin.eta_validation_split(TRAIN)
    pd.testing.assert_frame_equal(a1, t3_a)
    pd.testing.assert_frame_equal(b1, t3_b)
    assert len(a1) == 7654
    assert len(b1) == 1914
    assert a1.index.tolist()[:3] == [5487, 3522, 6916]
    assert b1.index.tolist()[:3] == [2513, 9411, 8745]


def test_no_overlap_and_partitions_cover_train() -> None:
    fit, val = eta_validation_split(TRAIN)
    assert set(fit.index).isdisjoint(set(val.index))
    assert len(fit) + len(val) == len(TRAIN)
    assert set(fit.index).union(set(val.index)) == set(TRAIN.index)


def test_tree_preprocessing_fit_on_fitting_only_and_consistent() -> None:
    fit, val = eta_validation_split(SMALL)
    freq = _freq(SMALL)
    feature_step, preprocessor = trees.fit_preprocessor_only(fit, freq)
    X_fit, names_fit = trees.transform_with_fitted(feature_step, preprocessor, fit)
    X_val, names_val = trees.transform_with_fitted(feature_step, preprocessor, val)
    assert names_fit == names_val
    assert X_fit.shape[1] == X_val.shape[1] == len(names_fit)
    assert np.isfinite(X_fit).all()
    assert np.isfinite(X_val).all()
    # Fitting stats must match fit partition, not full data.
    fit_features = build_features(fit, freq)
    prep_full = make_preprocessor(drop_first=False)
    prep_full.fit(build_features(SMALL, freq))
    # Ensure the scaler mean comes from fit numeric frame (not combined).
    scaler = preprocessor.named_transformers_["num"].named_steps["scale"]
    from sklearn.impute import SimpleImputer
    num_cols = [
        "items","order_value_inr","distance_km","prep_time_min","rider_load","promo_used",
        "hour","is_peak_hour","hour_sin","hour_cos","restaurant_freq","distance_x_rain",
        "rating","avg_prep_min","price_tier",
    ]
    expected = SimpleImputer(strategy="median").fit_transform(fit_features[num_cols]).mean(axis=0)
    np.testing.assert_allclose(scaler.mean_, expected, rtol=0, atol=1e-12)
    # encoder was fit (categories learned)
    enc_fit = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    assert hasattr(enc_fit, "categories_")


def test_random_forest_runs_oob_and_metrics() -> None:
    fit, val = eta_validation_split(SMALL)
    freq = _freq(SMALL)
    res = trees.run_random_forest(fit, val, freq)
    assert 0.0 < res["oob_r2"] < 1.0
    assert -1.0 < res["val_r2"] < 1.0
    assert np.isfinite(res["val_rmse"]) and res["val_rmse"] > 0
    preds = np.asarray(res["val_predictions"])
    assert preds.shape == (len(val),)
    assert np.isfinite(preds).all()
    model = res["pipeline"].named_steps["model"]
    assert model.oob_score is True
    assert hasattr(model, "oob_score_")


def test_xgboost_early_stopping_and_best_iteration() -> None:
    fit, val = eta_validation_split(SMALL)
    freq = _freq(SMALL)
    res = trees.run_xgboost(fit, val, freq)
    assert isinstance(res["best_iteration"], int)
    assert 0 <= res["best_iteration"] < trees.XGB_PARAMS["n_estimators"]
    assert np.isfinite(res["best_score"]) and res["best_score"] > 0
    assert np.isfinite(res["val_rmse"]) and res["val_rmse"] > 0
    assert np.isfinite(res["val_r2"])
    preds = np.asarray(res["val_predictions"])
    assert preds.shape == (len(val),)
    assert np.isfinite(preds).all()
    assert res["model"].best_iteration == res["best_iteration"]


def test_feature_importances_valid_and_aligned() -> None:
    fit, val = eta_validation_split(SMALL)
    freq = _freq(SMALL)
    res = trees.run_random_forest(fit, val, freq)
    names = res["feature_names"]
    imp = res["impurity_importance"]
    perm = res["permutation_importance"]
    assert set(imp["feature"]) == set(names)
    assert set(perm["feature"]) == set(names)
    assert len(imp) == len(names)
    assert len(perm) == len(names)
    assert (imp["importance"] >= 0).all()
    assert np.isfinite(perm["importance_mean"]).all()
    assert np.isfinite(perm["importance_std"]).all()
    assert len(imp.head(5)) == 5
    assert len(perm.head(5)) == 5
    assert res["pipeline"].named_steps["preprocess"].get_feature_names_out().tolist() == names


def test_no_leakage_columns_in_features() -> None:
    fit, val = eta_validation_split(SMALL)
    res = trees.run_random_forest(fit, val, _freq(SMALL))
    names = res["feature_names"]
    for col in ["order_id","customer_id","delivery_time_min","cancelled","refund_issued","is_value_outlier","order_ts","restaurant_id"]:
        assert not any(col in n for n in names)


def test_deterministic_results() -> None:
    fit, val = eta_validation_split(SMALL)
    freq = _freq(SMALL)
    r1 = trees.run_random_forest(fit, val, freq)
    r2 = trees.run_random_forest(fit, val, freq)
    np.testing.assert_allclose(r1["val_predictions"], r2["val_predictions"])
    assert r1["oob_r2"] == r2["oob_r2"]
    pd.testing.assert_frame_equal(r1["impurity_importance"], r2["impurity_importance"])
    x1 = trees.run_xgboost(fit, val, freq)
    x2 = trees.run_xgboost(fit, val, freq)
    assert x1["best_iteration"] == x2["best_iteration"]
    np.testing.assert_allclose(x1["val_predictions"], x2["val_predictions"])


def main() -> None:
    tests = [
        test_validation_split_reproducible_and_reused,
        test_no_overlap_and_partitions_cover_train,
        test_tree_preprocessing_fit_on_fitting_only_and_consistent,
        test_random_forest_runs_oob_and_metrics,
        test_xgboost_early_stopping_and_best_iteration,
        test_feature_importances_valid_and_aligned,
        test_no_leakage_columns_in_features,
        test_deterministic_results,
    ]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} Stage 1 task 5 tree-ensemble checks passed.")


if __name__ == "__main__":
    main()

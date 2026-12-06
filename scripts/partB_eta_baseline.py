"""
Part B Stage 1 - tasks 1 and 2 foundation.

This script does three things only:

1. Computes the training-set restaurant frequency table exactly as required:
   ``train["restaurant_id"].value_counts().to_dict()``.
2. Computes the mean-predictor baseline and its test RMSE (reporting only).
3. Fits the planned preprocessing on the training set and prints the
   linear-family design-matrix rank next to ``X.shape[1] + 1``.

It deliberately does not train any Stage 1 model. The test set is read only for
the baseline reporting figure and for no selection decision.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import FunctionTransformer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from features import (  # noqa: E402
    FEATURE_COLUMNS,
    build_features,
    make_feature_step,
    make_preprocessor,
    restaurant_frequency_counts,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
TARGET = "delivery_time_min"
SUCCESS_REDUCTION = 0.30


def rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    """Root mean squared error in the units of the target (minutes)."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    # Task 2(d): frequency counts come from the training set only. They use no
    # target, so computing them once on the whole training set is acceptable.
    freq_counts = restaurant_frequency_counts(train)

    y_train = train[TARGET]
    y_test = test[TARGET]

    # Task 1: baseline predicts the training-set mean for every order.
    baseline_value = float(y_train.mean())
    baseline_test_pred = np.full(len(test), baseline_value)
    baseline_test_rmse = rmse(y_test, baseline_test_pred)
    target_test_rmse = (1.0 - SUCCESS_REDUCTION) * baseline_test_rmse

    print("Part B Stage 1 - task 1 baseline")
    print(f"  training rows                : {len(train)}")
    print(f"  test rows                    : {len(test)}")
    print(f"  distinct training restaurants: {len(freq_counts)}")
    print(f"  baseline (training mean)     : {baseline_value:.6f} minutes")
    print(f"  baseline test RMSE           : {baseline_test_rmse:.6f} minutes")
    print(
        "  success threshold (30% lower):"
        f" {target_test_rmse:.6f} minutes or less"
    )

    # Task 2: build_features is the first step of every saved pipeline. For a
    # final/served pipeline the training-only dictionary is frozen through
    # kw_args; for CV/validation fits the step can derive counts from the rows it
    # is given. This sanity check uses the frozen whole-training dictionary.
    feature_step = make_feature_step(freq_counts)
    preprocessor = make_preprocessor(drop_first=True)

    train_features = feature_step.transform(train)
    missing = [column for column in FEATURE_COLUMNS if column not in train_features]
    assert not missing, f"build_features is missing columns: {missing}"

    transformed = preprocessor.fit_transform(train_features)
    dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    assert np.isfinite(dense).all(), "preprocessing produced non-finite values"

    design_matrix = np.column_stack([np.ones(len(dense)), dense])
    rank = int(np.linalg.matrix_rank(design_matrix))
    expected_rank = dense.shape[1] + 1
    print("\nPart B Stage 1 - task 2 preprocessing sanity")
    print(f"  transformed X shape          : {dense.shape}")
    print(f"  rank([1, X])                 : {rank}")
    print(f"  X.shape[1] + 1               : {expected_rank}")
    print(f"  full column rank             : {rank == expected_rank}")
    assert rank == expected_rank, "linear-family design matrix is rank-deficient"

    leaked = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier",
    }
    assert set(FEATURE_COLUMNS).isdisjoint(leaked), "leaky column in feature list"
    print(f"  feature columns              : {len(FEATURE_COLUMNS)}")


if __name__ == "__main__":
    main()

"""Focused checks for Part E Task 3 release gates."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlops.pipeline_gates import (  # noqa: E402
    EXPECTED_ENGINEERED_FEATURES,
    EXPECTED_TRANSFORMED_FEATURES,
    TARGET_CANCEL,
    TARGET_ETA,
    GateReason,
    GateResult,
    aggregate_exit_status,
    data_quality_gate,
    derive_cancellation_flags,
    evaluate_output_quality,
    load_cancel_threshold,
    load_frozen_pipelines,
    load_orders_csv,
    model_performance_gate,
    output_quality_gate,
)


class _FeatureStep:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        return self.frame.copy()


class _Preprocess:
    def __init__(self, matrix: np.ndarray, names: tuple[str, ...]) -> None:
        self.matrix = np.asarray(matrix, dtype=float)
        self.names = np.asarray(names, dtype=object)

    def get_feature_names_out(self) -> np.ndarray:
        return self.names.copy()

    def transform(self, engineered: pd.DataFrame) -> np.ndarray:
        return self.matrix.copy()


class _DataPipeline:
    def __init__(
        self,
        engineered: pd.DataFrame,
        matrix: np.ndarray,
        names: tuple[str, ...] = EXPECTED_TRANSFORMED_FEATURES,
    ) -> None:
        self.named_steps = {
            "features": _FeatureStep(engineered),
            "preprocess": _Preprocess(matrix, names),
        }


class _PredictionPipeline:
    def __init__(
        self,
        *,
        predictions: list[float] | np.ndarray | None = None,
        probabilities: list[float] | np.ndarray | None = None,
        proba: np.ndarray | None = None,
        forbid_predict: bool = False,
    ) -> None:
        self.predictions = predictions
        self.probabilities = probabilities
        self.proba = proba
        self.forbid_predict = forbid_predict

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.forbid_predict:
            raise AssertionError("default predict() must not be used for cancel risk")
        return np.asarray(self.predictions, dtype=float)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if self.proba is not None:
            return np.asarray(self.proba, dtype=float)
        positive = np.asarray(self.probabilities, dtype=float)
        return np.column_stack([1.0 - positive, positive])


def _data_fixture(
    rows: int = 20,
    positives: int = 2,
) -> tuple[pd.DataFrame, np.ndarray]:
    target = np.array([1] * positives + [0] * (rows - positives), dtype=int)
    engineered = pd.DataFrame(
        {
            feature: np.arange(rows, dtype=float) + index * 0.25
            for index, feature in enumerate(EXPECTED_ENGINEERED_FEATURES)
        }
    )
    engineered[TARGET_CANCEL] = target
    matrix = np.column_stack(
        [np.arange(rows, dtype=float) + index * 0.01 for index in range(32)]
    )
    return engineered, matrix


def _data_pipelines(
    engineered: pd.DataFrame,
    matrix: np.ndarray,
    *,
    names: tuple[str, ...] = EXPECTED_TRANSFORMED_FEATURES,
) -> dict[str, _DataPipeline]:
    return {
        "eta_pipeline": _DataPipeline(engineered, matrix, names),
        "cancel_pipeline": _DataPipeline(engineered, matrix, names),
    }


def _codes(result: GateResult) -> set[str]:
    return {reason.code for reason in result.reasons}


def test_load_csv_preserves_literal_na() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "orders.csv"
        path.write_text(
            "city,items,weather\n,1,\nNA,2,NA\nPune,3,clear\n",
            encoding="utf-8",
        )
        frame = load_orders_csv(path)
    assert pd.isna(frame.loc[0, "city"])
    assert frame.loc[1, "city"] == "NA"
    assert pd.isna(frame.loc[0, "weather"])
    assert frame.loc[1, "weather"] == "NA"


def test_valid_data_and_passing_gates() -> None:
    engineered, matrix = _data_fixture()
    result = data_quality_gate(engineered, _data_pipelines(engineered, matrix))
    assert result.passed, result.reasons
    assert result.metrics["engineered_feature_counts"] == {
        "eta_pipeline": 20,
        "cancel_pipeline": 20,
    }
    assert result.metrics["transformed_feature_counts"] == {
        "eta_pipeline": 32,
        "cancel_pipeline": 32,
    }

    train = load_orders_csv(REPO_ROOT / "data" / "train.csv")
    test = load_orders_csv(REPO_ROOT / "data" / "test.csv")
    pipelines = load_frozen_pipelines()
    threshold = load_cancel_threshold()
    assert abs(threshold - 0.09) < 1e-12

    data_result = data_quality_gate(train, pipelines)
    performance_result = model_performance_gate(
        train,
        test,
        pipelines["eta_pipeline"],
        pipelines["cancel_pipeline"],
    )
    output_result = output_quality_gate(
        test,
        pipelines["eta_pipeline"],
        pipelines["cancel_pipeline"],
        threshold,
    )
    assert data_result.passed, data_result.reasons
    assert performance_result.passed, performance_result.reasons
    assert output_result.passed, output_result.reasons
    assert abs(performance_result.metrics["eta_baseline_rmse"] - 14.749624) < 1e-4
    assert abs(performance_result.metrics["eta_test_rmse"] - 4.914220) < 1e-4
    assert (
        abs(performance_result.metrics["eta_rmse_reduction_pct"] - 66.682402) < 1e-3
    )
    assert abs(performance_result.metrics["cancel_average_precision"] - 0.329525) < 1e-4
    assert abs(performance_result.metrics["cancel_positive_prevalence"] - 0.065635) < 1e-4
    assert output_result.metrics["threshold"] == threshold
    assert output_result.metrics["cancel_flag_threshold_mismatch_count"] == 0
    assert output_result.metrics["cancel_flag_positive_count"] == 490
    assert aggregate_exit_status([data_result, performance_result, output_result]) == 0


def test_constant_feature_rejection() -> None:
    engineered, matrix = _data_fixture()
    matrix[:, 0] = 4.0
    result = data_quality_gate(engineered, _data_pipelines(engineered, matrix))
    assert not result.passed
    assert "constant_feature_after_preprocessing" in _codes(result)
    assert "eta_pipeline:num__items" in result.metrics["constant_features"]


def test_incorrect_feature_count() -> None:
    engineered, matrix = _data_fixture()
    missing_engineered = engineered.drop(columns=["distance_band"])
    result = data_quality_gate(
        engineered,
        _data_pipelines(missing_engineered, matrix),
    )
    assert not result.passed
    assert "engineered_feature_count_mismatch" in _codes(result)

    short_names = EXPECTED_TRANSFORMED_FEATURES[:-1]
    short_matrix = matrix[:, :-1]
    result = data_quality_gate(
        engineered,
        _data_pipelines(engineered, short_matrix, names=short_names),
    )
    assert not result.passed
    assert "transformed_feature_count_mismatch" in _codes(result)


def test_missing_or_nonfinite_transformed_values() -> None:
    engineered, matrix = _data_fixture()
    matrix[0, 0] = np.nan
    matrix[1, 1] = np.inf
    result = data_quality_gate(engineered, _data_pipelines(engineered, matrix))
    assert not result.passed
    codes = _codes(result)
    assert "missing_values_after_preprocessing" in codes
    assert "nonfinite_values_after_preprocessing" in codes
    assert result.metrics["missing_after_preprocessing_total"] >= 2
    assert result.metrics["nonfinite_after_preprocessing_total"] >= 2


def test_nonbinary_or_missing_target() -> None:
    engineered, matrix = _data_fixture()
    nonbinary = engineered.copy()
    nonbinary.loc[nonbinary.index[0], TARGET_CANCEL] = 2
    result = data_quality_gate(nonbinary, _data_pipelines(nonbinary, matrix))
    assert not result.passed
    assert "target_not_binary" in _codes(result)

    missing = engineered.copy()
    missing.loc[missing.index[0], TARGET_CANCEL] = np.nan
    result = data_quality_gate(missing, _data_pipelines(missing, matrix))
    assert not result.passed
    assert "target_missing_values" in _codes(result)

    no_target = engineered.drop(columns=[TARGET_CANCEL])
    result = data_quality_gate(no_target, _data_pipelines(no_target, matrix))
    assert not result.passed
    assert "target_column_missing" in _codes(result)


def test_minority_share_below_threshold_and_relaxation() -> None:
    engineered, matrix = _data_fixture(rows=100, positives=4)
    pipelines = _data_pipelines(engineered, matrix)
    result = data_quality_gate(engineered, pipelines)
    assert not result.passed
    assert "minority_class_share_below_threshold" in _codes(result)
    assert abs(result.metrics["minority_class_share"] - 0.04) < 1e-12

    relaxed = data_quality_gate(engineered, pipelines, minority_threshold=0.03)
    assert relaxed.passed, relaxed.reasons

    boundary, boundary_matrix = _data_fixture(rows=20, positives=1)
    boundary_result = data_quality_gate(
        boundary,
        _data_pipelines(boundary, boundary_matrix),
    )
    assert boundary_result.passed, boundary_result.reasons
    assert abs(boundary_result.metrics["minority_class_share"] - 0.05) < 1e-12


def _performance_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame(
        {
            TARGET_ETA: [8.0, 12.0, 8.0, 12.0],
            TARGET_CANCEL: [1, 0, 0, 0],
        }
    )
    test = pd.DataFrame(
        {
            TARGET_ETA: [10.0, 20.0, 10.0, 20.0],
            TARGET_CANCEL: [1, 0, 0, 0],
        }
    )
    return train, test


def test_insufficient_model_performance() -> None:
    train, test = _performance_frames()
    eta = _PredictionPipeline(predictions=[10.0, 10.0, 10.0, 10.0])
    cancel = _PredictionPipeline(probabilities=[0.1, 0.9, 0.8, 0.7])
    result = model_performance_gate(train, test, eta, cancel)
    assert not result.passed
    codes = _codes(result)
    assert "eta_rmse_above_threshold" in codes
    assert "cancel_average_precision_below_required" in codes
    assert result.metrics["eta_rmse_to_baseline_ratio"] > 0.70
    assert result.metrics["eta_rmse_reduction_pct"] == 0.0


def test_invalid_probabilities() -> None:
    train, test = _performance_frames()
    eta = _PredictionPipeline(predictions=[10.0, 20.0, 10.0, 20.0])
    cancel = _PredictionPipeline(
        probabilities=[np.nan, -0.2, 1.2, 0.5],
    )
    result = model_performance_gate(train, test, eta, cancel)
    assert not result.passed
    codes = _codes(result)
    assert "cancel_probability_nonfinite" in codes
    assert "cancel_probability_out_of_range" in codes
    assert result.metrics["cancel_probability_nonfinite_count"] == 1
    assert result.metrics["cancel_average_precision"] is None


def test_nonpositive_eta_predictions() -> None:
    result = evaluate_output_quality(
        [0.0, -1.0, 2.0],
        [0.09, 0.10, 0.08],
        0.09,
    )
    assert not result.passed
    assert "eta_predictions_nonpositive" in _codes(result)
    assert result.metrics["eta_nonpositive_count"] == 2


def test_invalid_cancellation_labels() -> None:
    result = evaluate_output_quality(
        [1.0, 2.0, 3.0],
        [0.09, 0.10, 0.08],
        0.09,
        cancellation_flags=[0, 2, 1],
    )
    assert not result.passed
    assert "cancel_flags_not_binary" in _codes(result)

    mismatch = evaluate_output_quality(
        [1.0, 2.0, 3.0],
        [0.09, 0.10, 0.08],
        0.09,
        cancellation_flags=[0, 0, 1],
    )
    assert not mismatch.passed
    assert "cancel_flags_threshold_mismatch" in _codes(mismatch)


def test_threshold_boundary_behavior() -> None:
    probabilities = np.array([0.089999999, 0.09, 0.090000001])
    flags = derive_cancellation_flags(probabilities, 0.09)
    assert flags.tolist() == [0, 1, 1]
    result = evaluate_output_quality(
        [10.0, 11.0, 12.0],
        probabilities,
        0.09,
        cancellation_flags=flags,
    )
    assert result.passed, result.reasons
    assert result.metrics["cancel_flag_threshold_mismatch_count"] == 0


def test_output_gate_uses_predict_proba_not_default_predict() -> None:
    test = pd.DataFrame({TARGET_CANCEL: [0, 1], "items": [1, 2]})
    eta = _PredictionPipeline(predictions=[10.0, 20.0])
    cancel = _PredictionPipeline(
        probabilities=[0.09, 0.08],
        forbid_predict=True,
    )
    result = output_quality_gate(test, eta, cancel, 0.09)
    assert result.passed, result.reasons
    assert result.metrics["cancel_flag_positive_count"] == 1


def test_correct_exit_status_aggregation() -> None:
    passed = GateResult("a", True, [], {})
    failed = GateResult("b", False, [GateReason("x", "failed")], {})
    assert aggregate_exit_status([passed, passed]) == 0
    assert aggregate_exit_status([passed, failed]) == 1
    assert aggregate_exit_status([failed]) == 1
    assert aggregate_exit_status([]) == 1


def main() -> None:
    tests = [
        test_load_csv_preserves_literal_na,
        test_valid_data_and_passing_gates,
        test_constant_feature_rejection,
        test_incorrect_feature_count,
        test_missing_or_nonfinite_transformed_values,
        test_nonbinary_or_missing_target,
        test_minority_share_below_threshold_and_relaxation,
        test_insufficient_model_performance,
        test_invalid_probabilities,
        test_nonpositive_eta_predictions,
        test_invalid_cancellation_labels,
        test_threshold_boundary_behavior,
        test_output_gate_uses_predict_proba_not_default_predict,
        test_correct_exit_status_aggregation,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} Part E Task 3 release-gate checks passed.")


if __name__ == "__main__":
    main()

"""Reusable release gates for the frozen Zomato Order Intelligence pipelines."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import src.features as _features  # noqa: E402

sys.modules.setdefault("features", _features)

from src.features import FEATURE_COLUMNS as SRC_FEATURE_COLUMNS  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
ETA_MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"

TARGET_ETA = "delivery_time_min"
TARGET_CANCEL = "cancelled"

DEFAULT_MINORITY_CLASS_SHARE = 0.05
ETA_RMSE_BASELINE_RATIO_LIMIT = 0.70
CANCEL_AP_PREVALENCE_MULTIPLIER = 2.0

EXPECTED_ENGINEERED_FEATURE_COUNT = 20
EXPECTED_TRANSFORMED_FEATURE_COUNT = 32

# Approved feature contract frozen from Part B Stage 1 design.
EXPECTED_ENGINEERED_FEATURES: tuple[str, ...] = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "distance_x_rain",
    "rating",
    "avg_prep_min",
    "price_tier",
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
)

EXPECTED_TRANSFORMED_FEATURES: tuple[str, ...] = (
    "num__items",
    "num__order_value_inr",
    "num__distance_km",
    "num__prep_time_min",
    "num__rider_load",
    "num__promo_used",
    "num__hour",
    "num__is_peak_hour",
    "num__hour_sin",
    "num__hour_cos",
    "num__restaurant_freq",
    "num__distance_x_rain",
    "num__rating",
    "num__avg_prep_min",
    "num__price_tier",
    "cat__city_Delhi",
    "cat__city_Hyderabad",
    "cat__city_Mumbai",
    "cat__city_Pune",
    "cat__weather_heavy_rain",
    "cat__weather_rain",
    "cat__payment_mode_cod",
    "cat__payment_mode_upi",
    "cat__payment_mode_wallet",
    "cat__cuisine_Chinese",
    "cat__cuisine_Desserts",
    "cat__cuisine_North Indian",
    "cat__cuisine_Pizza",
    "cat__cuisine_South Indian",
    "cat__distance_band_medium",
    "cat__distance_band_missing",
    "cat__distance_band_short",
)


@dataclass(frozen=True)
class GateReason:
    code: str
    message: str


@dataclass
class GateResult:
    name: str
    passed: bool
    reasons: list[GateReason]
    metrics: dict[str, Any]


def load_orders_csv(path: Path | str) -> pd.DataFrame:
    """Load raw order data preserving literal "NA" text like Part A."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def load_frozen_pipelines(
    eta_path: Path | str = ETA_MODEL_PATH,
    cancel_path: Path | str = CANCEL_MODEL_PATH,
) -> dict[str, Any]:
    return {
        "eta_pipeline": joblib.load(eta_path),
        "cancel_pipeline": joblib.load(cancel_path),
    }


def load_cancel_threshold(path: Path | str = CANCEL_THRESHOLD_PATH) -> float:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    return float(config["threshold"])


def _result(name: str, reasons: list[GateReason], metrics: dict[str, Any]) -> GateResult:
    return GateResult(name=name, passed=not reasons, reasons=reasons, metrics=metrics)


def _as_dense_float(values: Any) -> np.ndarray:
    if hasattr(values, "toarray"):
        values = values.toarray()
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    return array


def _engineered_frame(pipeline: Any, train: pd.DataFrame) -> pd.DataFrame | None:
    if not hasattr(pipeline, "named_steps"):
        return None
    feature_step = pipeline.named_steps.get("features")
    if feature_step is None or not hasattr(feature_step, "transform"):
        return None
    drop_columns = [
        column for column in (TARGET_ETA, TARGET_CANCEL) if column in train.columns
    ]
    raw = train.drop(columns=drop_columns)
    engineered = feature_step.transform(raw)
    return engineered if isinstance(engineered, pd.DataFrame) else None


def data_quality_gate(
    train: pd.DataFrame,
    pipelines: Mapping[str, Any],
    *,
    minority_threshold: float = DEFAULT_MINORITY_CLASS_SHARE,
) -> GateResult:
    """Gate 1: validate training-data contract and fitted preprocessing output."""
    reasons: list[GateReason] = []
    metrics: dict[str, Any] = {
        "rows": int(len(train)),
        "minority_class_share_threshold": float(minority_threshold),
        "pipelines": {},
    }

    if not isinstance(minority_threshold, (int, float)) or not math.isfinite(
        float(minority_threshold)
    ) or not 0.0 <= float(minority_threshold) <= 0.5:
        reasons.append(
            GateReason(
                "invalid_minority_threshold",
                f"threshold={minority_threshold!r} must be finite and in [0, 0.5]",
            )
        )

    if tuple(SRC_FEATURE_COLUMNS) != EXPECTED_ENGINEERED_FEATURES:
        reasons.append(
            GateReason(
                "approved_feature_contract_mismatch",
                "src.features.FEATURE_COLUMNS differs from the approved 20-feature contract",
            )
        )
    if (
        len(EXPECTED_ENGINEERED_FEATURES) != EXPECTED_ENGINEERED_FEATURE_COUNT
        or len(set(EXPECTED_ENGINEERED_FEATURES)) != EXPECTED_ENGINEERED_FEATURE_COUNT
    ):
        reasons.append(
            GateReason(
                "approved_feature_contract_mismatch",
                "approved engineered feature contract does not contain exactly 20 unique features",
            )
        )
    if (
        len(EXPECTED_TRANSFORMED_FEATURES) != EXPECTED_TRANSFORMED_FEATURE_COUNT
        or len(set(EXPECTED_TRANSFORMED_FEATURES))
        != EXPECTED_TRANSFORMED_FEATURE_COUNT
    ):
        reasons.append(
            GateReason(
                "approved_feature_contract_mismatch",
                "approved transformed feature contract does not contain exactly 32 unique features",
            )
        )

    if TARGET_CANCEL not in train.columns:
        reasons.append(
            GateReason("target_column_missing", f"missing {TARGET_CANCEL!r} column")
        )
    else:
        target = train[TARGET_CANCEL]
        missing_target = int(target.isna().sum())
        if missing_target:
            reasons.append(
                GateReason(
                    "target_missing_values",
                    f"{missing_target} missing values in {TARGET_CANCEL!r}",
                )
            )
        values_present = set(pd.unique(target.dropna()).tolist())
        metrics["target_values"] = sorted(
            [value for value in values_present if isinstance(value, (int, float, np.number))]
        ) if all(isinstance(value, (int, float, np.number, np.bool_, bool)) for value in values_present) else [str(value) for value in sorted(values_present, key=str)]
        is_binary = values_present.issubset({0, 1})
        if not is_binary:
            reasons.append(
                GateReason(
                    "target_not_binary",
                    f"observed target values={sorted(values_present, key=str)!r}; expected only 0 and 1",
                )
            )
        class_counts = {
            "negative": int((target == 0).sum()),
            "positive": int((target == 1).sum()),
        }
        metrics["class_counts"] = class_counts
        missing_classes = [label for label, count in ((0, class_counts["negative"]), (1, class_counts["positive"])) if count == 0]
        if is_binary and missing_classes:
            reasons.append(
                GateReason(
                    "target_missing_class",
                    f"target must contain both classes; missing={missing_classes}",
                )
            )
        if is_binary and class_counts["negative"] + class_counts["positive"] > 0:
            total = class_counts["negative"] + class_counts["positive"]
            minority_share = min(class_counts["negative"], class_counts["positive"]) / total
            metrics["minority_class_share"] = float(minority_share)
            if minority_share < float(minority_threshold):
                reasons.append(
                    GateReason(
                        "minority_class_share_below_threshold",
                        f"minority_share={minority_share:.6f} threshold={float(minority_threshold):.6f}",
                    )
                )
        else:
            metrics["minority_class_share"] = 0.0

    if not pipelines:
        reasons.append(GateReason("no_pipelines", "no frozen pipelines supplied"))

    total_missing = 0
    total_inf = 0
    all_constants: set[str] = set()
    engineered_counts: dict[str, int] = {}
    transformed_counts: dict[str, int] = {}

    for name, pipeline in pipelines.items():
        pipeline_metrics: dict[str, Any] = {}
        if not hasattr(pipeline, "named_steps"):
            reasons.append(
                GateReason(
                    "pipeline_structure_invalid",
                    f"pipeline={name} has no named_steps",
                )
            )
            metrics["pipelines"][name] = pipeline_metrics
            continue

        engineered = _engineered_frame(pipeline, train)
        if engineered is None:
            reasons.append(
                GateReason(
                    "engineered_features_invalid",
                    f"pipeline={name} did not produce an engineered DataFrame",
                )
            )
            metrics["pipelines"][name] = pipeline_metrics
            continue

        present_engineered = [
            feature for feature in EXPECTED_ENGINEERED_FEATURES if feature in engineered.columns
        ]
        missing_engineered = [
            feature for feature in EXPECTED_ENGINEERED_FEATURES if feature not in engineered.columns
        ]
        engineered_count = len(present_engineered)
        engineered_counts[name] = engineered_count
        pipeline_metrics["engineered_feature_count"] = engineered_count
        if engineered_count != EXPECTED_ENGINEERED_FEATURE_COUNT or missing_engineered:
            reasons.append(
                GateReason(
                    "engineered_feature_count_mismatch",
                    f"pipeline={name} actual={engineered_count} expected={EXPECTED_ENGINEERED_FEATURE_COUNT} missing={missing_engineered}",
                )
            )

        preprocess = pipeline.named_steps.get("preprocess")
        if preprocess is None or not hasattr(preprocess, "transform"):
            reasons.append(
                GateReason(
                    "pipeline_structure_invalid",
                    f"pipeline={name} has no preprocess step",
                )
            )
            metrics["pipelines"][name] = pipeline_metrics
            continue

        try:
            transformed_names = tuple(
                str(feature) for feature in preprocess.get_feature_names_out()
            )
        except Exception as exc:
            reasons.append(
                GateReason(
                    "transformed_feature_names_unavailable",
                    f"pipeline={name} error={type(exc).__name__}: {exc}",
                )
            )
            metrics["pipelines"][name] = pipeline_metrics
            continue

        transformed_count = len(transformed_names)
        transformed_counts[name] = transformed_count
        pipeline_metrics["transformed_feature_count"] = transformed_count
        if transformed_count != EXPECTED_TRANSFORMED_FEATURE_COUNT:
            reasons.append(
                GateReason(
                    "transformed_feature_count_mismatch",
                    f"pipeline={name} actual={transformed_count} expected={EXPECTED_TRANSFORMED_FEATURE_COUNT}",
                )
            )
        elif transformed_names != EXPECTED_TRANSFORMED_FEATURES:
            missing_names = [
                feature for feature in EXPECTED_TRANSFORMED_FEATURES if feature not in transformed_names
            ]
            unexpected_names = [
                feature for feature in transformed_names if feature not in EXPECTED_TRANSFORMED_FEATURES
            ]
            reasons.append(
                GateReason(
                    "transformed_feature_names_mismatch",
                    f"pipeline={name} missing={missing_names[:5]} unexpected={unexpected_names[:5]}",
                )
            )

        try:
            matrix = _as_dense_float(preprocess.transform(engineered))
        except Exception as exc:
            reasons.append(
                GateReason(
                    "preprocessing_transform_failed",
                    f"pipeline={name} error={type(exc).__name__}: {exc}",
                )
            )
            metrics["pipelines"][name] = pipeline_metrics
            continue

        if matrix.shape[0] != len(train):
            reasons.append(
                GateReason(
                    "transformed_row_count_mismatch",
                    f"pipeline={name} actual={matrix.shape[0]} expected={len(train)}",
                )
            )
        if matrix.shape[1] != EXPECTED_TRANSFORMED_FEATURE_COUNT:
            reasons.append(
                GateReason(
                    "transformed_feature_count_mismatch",
                    f"pipeline={name} matrix_columns={matrix.shape[1]} expected={EXPECTED_TRANSFORMED_FEATURE_COUNT}",
                )
            )

        missing_mask = np.isnan(matrix)
        nonfinite_mask = ~np.isfinite(matrix)
        missing_count = int(missing_mask.sum())
        inf_count = int(np.isinf(matrix).sum())
        pipeline_metrics["missing_after_preprocessing"] = missing_count
        pipeline_metrics["nonfinite_after_preprocessing"] = inf_count
        total_missing += missing_count
        total_inf += inf_count
        if missing_count:
            missing_columns = [
                str(transformed_names[index]) if index < len(transformed_names) else str(index)
                for index in np.where(missing_mask.any(axis=0))[0]
            ]
            reasons.append(
                GateReason(
                    "missing_values_after_preprocessing",
                    f"pipeline={name} count={missing_count} columns={missing_columns[:5]}",
                )
            )
        if inf_count or (nonfinite_mask.any() and not missing_count):
            bad_columns = [
                str(transformed_names[index]) if index < len(transformed_names) else str(index)
                for index in np.where(nonfinite_mask.any(axis=0))[0]
            ]
            reasons.append(
                GateReason(
                    "nonfinite_values_after_preprocessing",
                    f"pipeline={name} nonfinite_total={int(nonfinite_mask.sum())} columns={bad_columns[:5]}",
                )
            )

        constants: list[str] = []
        for column_index in range(matrix.shape[1]):
            column = matrix[:, column_index]
            if np.isfinite(column).all() and np.unique(column).size <= 1:
                column_name = (
                    str(transformed_names[column_index])
                    if column_index < len(transformed_names)
                    else f"column_{column_index}"
                )
                constants.append(column_name)
                all_constants.add(f"{name}:{column_name}")
        pipeline_metrics["constant_features"] = constants
        if constants:
            reasons.append(
                GateReason(
                    "constant_feature_after_preprocessing",
                    f"pipeline={name} columns={constants}",
                )
            )
        metrics["pipelines"][name] = pipeline_metrics

    metrics["engineered_feature_counts"] = engineered_counts
    metrics["transformed_feature_counts"] = transformed_counts
    metrics["missing_after_preprocessing_total"] = total_missing
    metrics["nonfinite_after_preprocessing_total"] = total_inf
    metrics["constant_features"] = sorted(all_constants)
    return _result("data_quality", reasons, metrics)


def _extract_positive_probabilities(
    pipeline: Any, frame: pd.DataFrame
) -> tuple[np.ndarray | None, str | None]:
    proba = _as_dense_float(pipeline.predict_proba(frame))
    if proba.ndim != 2 or proba.shape[1] < 2:
        return None, f"predict_proba shape={proba.shape}; expected two class columns"
    classes = getattr(pipeline, "classes_", None)
    positive_index = 1
    if classes is not None:
        class_list = np.asarray(classes).tolist()
        if 1 not in class_list:
            return None, f"classes_={class_list!r} does not contain positive class 1"
        positive_index = class_list.index(1)
    return proba[:, positive_index], None


def model_performance_gate(
    train: pd.DataFrame,
    test: pd.DataFrame,
    eta_pipeline: Any,
    cancel_pipeline: Any,
    *,
    eta_rmse_baseline_ratio_limit: float = ETA_RMSE_BASELINE_RATIO_LIMIT,
    cancel_ap_prevalence_multiplier: float = CANCEL_AP_PREVALENCE_MULTIPLIER,
) -> GateResult:
    """Gate 2: evaluate frozen models on the held-out test set."""
    reasons: list[GateReason] = []
    metrics: dict[str, Any] = {
        "eta_rmse_baseline_ratio_limit": float(eta_rmse_baseline_ratio_limit),
        "cancel_average_precision_prevalence_multiplier": float(
            cancel_ap_prevalence_multiplier
        ),
        "test_rows": int(len(test)),
    }

    if TARGET_ETA not in train.columns or TARGET_ETA not in test.columns:
        reasons.append(
            GateReason(
                "eta_target_missing",
                f"{TARGET_ETA!r} must exist in train and test",
            )
        )
        y_train_eta = y_test_eta = None
    else:
        try:
            y_train_eta = np.asarray(train[TARGET_ETA], dtype=float)
            y_test_eta = np.asarray(test[TARGET_ETA], dtype=float)
        except (TypeError, ValueError) as exc:
            reasons.append(
                GateReason("eta_target_invalid", f"{type(exc).__name__}: {exc}")
            )
            y_train_eta = y_test_eta = None

    if y_train_eta is not None and y_test_eta is not None:
        baseline_value = float(np.mean(y_train_eta))
        metrics["eta_training_mean_baseline_minutes"] = baseline_value
        if not math.isfinite(baseline_value):
            reasons.append(
                GateReason(
                    "eta_baseline_nonfinite",
                    f"training mean={baseline_value!r}",
                )
            )
        baseline_rmse = float(np.sqrt(np.mean((y_test_eta - baseline_value) ** 2)))
        metrics["eta_baseline_rmse"] = baseline_rmse
        try:
            eta_predictions = np.asarray(eta_pipeline.predict(test), dtype=float)
        except Exception as exc:
            eta_predictions = None
            reasons.append(
                GateReason(
                    "eta_prediction_failed",
                    f"{type(exc).__name__}: {exc}",
                )
            )
        if eta_predictions is not None:
            if len(eta_predictions) != len(test):
                reasons.append(
                    GateReason(
                        "eta_prediction_length_mismatch",
                        f"actual={len(eta_predictions)} expected={len(test)}",
                    )
                )
            else:
                if not np.isfinite(eta_predictions).all():
                    reasons.append(
                        GateReason(
                            "eta_predictions_nonfinite",
                            f"count={int((~np.isfinite(eta_predictions)).sum())}",
                        )
                    )
                    metrics["eta_test_rmse"] = None
                    metrics["eta_rmse_reduction_pct"] = None
                else:
                    eta_rmse = float(
                        np.sqrt(np.mean((y_test_eta - eta_predictions) ** 2))
                    )
                    metrics["eta_test_rmse"] = eta_rmse
                    if baseline_rmse > 0 and math.isfinite(baseline_rmse):
                        ratio = eta_rmse / baseline_rmse
                        reduction_pct = (1.0 - ratio) * 100.0
                        metrics["eta_rmse_to_baseline_ratio"] = float(ratio)
                        metrics["eta_rmse_reduction_pct"] = float(reduction_pct)
                        if ratio > float(eta_rmse_baseline_ratio_limit):
                            reasons.append(
                                GateReason(
                                    "eta_rmse_above_threshold",
                                    f"eta_rmse={eta_rmse:.6f} baseline_rmse={baseline_rmse:.6f} ratio={ratio:.6f} limit={float(eta_rmse_baseline_ratio_limit):.6f}",
                                )
                            )
                    else:
                        reasons.append(
                            GateReason(
                                "eta_baseline_rmse_invalid",
                                f"baseline_rmse={baseline_rmse!r}",
                            )
                        )
                    metrics["eta_prediction_count"] = int(len(eta_predictions))

    if TARGET_CANCEL not in test.columns:
        reasons.append(
            GateReason(
                "cancel_target_missing",
                f"{TARGET_CANCEL!r} must exist in test",
            )
        )
        y_test_cancel = None
    else:
        try:
            y_test_cancel = np.asarray(test[TARGET_CANCEL], dtype=float)
        except (TypeError, ValueError) as exc:
            reasons.append(
                GateReason("cancel_target_invalid", f"{type(exc).__name__}: {exc}")
            )
            y_test_cancel = None
        if y_test_cancel is not None:
            if not np.isfinite(y_test_cancel).all() or not set(
                np.unique(y_test_cancel).tolist()
            ).issubset({0.0, 1.0}):
                reasons.append(
                    GateReason(
                        "cancel_target_invalid",
                        "test target must contain only finite binary 0/1 labels",
                    )
                )
                y_test_cancel = None
        if y_test_cancel is not None:
            prevalence = float(np.mean(y_test_cancel == 1.0))
            required_ap = float(cancel_ap_prevalence_multiplier) * prevalence
            metrics["cancel_positive_prevalence"] = prevalence
            metrics["cancel_required_average_precision"] = required_ap
            probs, extraction_error = _extract_positive_probabilities(
                cancel_pipeline, test
            )
            if extraction_error is not None or probs is None:
                reasons.append(
                    GateReason(
                        "cancel_probability_extraction_failed",
                        extraction_error or "positive-class probabilities unavailable",
                    )
                )
            else:
                if len(probs) != len(test):
                    reasons.append(
                        GateReason(
                            "cancel_probability_length_mismatch",
                            f"actual={len(probs)} expected={len(test)}",
                        )
                    )
                else:
                    finite_mask = np.isfinite(probs)
                    nonfinite_count = int((~finite_mask).sum())
                    metrics["cancel_probability_nonfinite_count"] = nonfinite_count
                    if nonfinite_count:
                        reasons.append(
                            GateReason(
                                "cancel_probability_nonfinite",
                                f"count={nonfinite_count}",
                            )
                        )
                    if finite_mask.any():
                        finite_probs = probs[finite_mask]
                        metrics["cancel_probability_min"] = float(
                            np.min(finite_probs)
                        )
                        metrics["cancel_probability_max"] = float(
                            np.max(finite_probs)
                        )
                        out_of_range = int(
                            (
                                (finite_probs < 0.0) | (finite_probs > 1.0)
                            ).sum()
                        )
                        if out_of_range:
                            reasons.append(
                                GateReason(
                                    "cancel_probability_out_of_range",
                                    f"count={out_of_range} min={float(np.min(finite_probs)):.6f} max={float(np.max(finite_probs)):.6f}",
                                )
                            )
                    else:
                        metrics["cancel_probability_min"] = None
                        metrics["cancel_probability_max"] = None

                    if nonfinite_count == 0:
                        average_precision = float(
                            average_precision_score(y_test_cancel, probs)
                        )
                        metrics["cancel_average_precision"] = average_precision
                        if (
                            not math.isfinite(average_precision)
                            or average_precision < required_ap
                        ):
                            reasons.append(
                                GateReason(
                                    "cancel_average_precision_below_required",
                                    f"average_precision={average_precision:.6f} required={required_ap:.6f} prevalence={prevalence:.6f}",
                                )
                            )
                    else:
                        metrics["cancel_average_precision"] = None
                    metrics["cancel_probability_count"] = int(len(probs))

    return _result("model_performance", reasons, metrics)


def derive_cancellation_flags(
    probabilities: Sequence[float] | np.ndarray, threshold: float
) -> np.ndarray:
    """Apply the saved threshold with >= semantics; class 1 uses predict_proba."""
    values = np.asarray(probabilities, dtype=float)
    return (values >= float(threshold)).astype(int)


def evaluate_output_quality(
    eta_predictions: Sequence[float] | np.ndarray,
    cancel_probabilities: Sequence[float] | np.ndarray,
    threshold: float,
    *,
    cancellation_flags: Sequence[Any] | np.ndarray | None = None,
) -> GateResult:
    """Validate output contracts and threshold semantics on supplied predictions."""
    reasons: list[GateReason] = []
    eta = np.asarray(eta_predictions, dtype=float)
    probs = np.asarray(cancel_probabilities, dtype=float)
    threshold_value = float(threshold)
    metrics: dict[str, Any] = {
        "threshold": threshold_value,
        "eta_prediction_count": int(len(eta)),
        "cancel_probability_count": int(len(probs)),
    }

    if not math.isfinite(threshold_value):
        reasons.append(
            GateReason(
                "cancel_threshold_invalid",
                f"threshold={threshold!r}",
            )
        )
    if len(eta) != len(probs):
        reasons.append(
            GateReason(
                "output_length_mismatch",
                f"eta_count={len(eta)} cancel_count={len(probs)}",
            )
        )

    if len(eta):
        eta_finite_mask = np.isfinite(eta)
        metrics["eta_nonfinite_count"] = int((~eta_finite_mask).sum())
        if (~eta_finite_mask).any():
            reasons.append(
                GateReason(
                    "eta_predictions_nonfinite",
                    f"count={int((~eta_finite_mask).sum())}",
                )
            )
        nonpositive = eta_finite_mask & (eta <= 0.0)
        metrics["eta_nonpositive_count"] = int(nonpositive.sum())
        if nonpositive.any():
            reasons.append(
                GateReason(
                    "eta_predictions_nonpositive",
                    f"count={int(nonpositive.sum())} min={float(np.min(eta[eta_finite_mask])):.6f}",
                )
            )
        if eta_finite_mask.any():
            metrics["eta_min"] = float(np.min(eta[eta_finite_mask]))
            metrics["eta_max"] = float(np.max(eta[eta_finite_mask]))
        else:
            metrics["eta_min"] = None
            metrics["eta_max"] = None
    else:
        metrics["eta_nonfinite_count"] = 0
        metrics["eta_nonpositive_count"] = 0
        metrics["eta_min"] = None
        metrics["eta_max"] = None

    if len(probs):
        prob_finite_mask = np.isfinite(probs)
        metrics["cancel_probability_nonfinite_count"] = int(
            (~prob_finite_mask).sum()
        )
        if (~prob_finite_mask).any():
            reasons.append(
                GateReason(
                    "cancel_probability_nonfinite",
                    f"count={int((~prob_finite_mask).sum())}",
                )
            )
        if prob_finite_mask.any():
            finite_probs = probs[prob_finite_mask]
            metrics["cancel_probability_min"] = float(np.min(finite_probs))
            metrics["cancel_probability_max"] = float(np.max(finite_probs))
            range_bad = int(
                ((finite_probs < 0.0) | (finite_probs > 1.0)).sum()
            )
            if range_bad:
                reasons.append(
                    GateReason(
                        "cancel_probability_out_of_range",
                        f"count={range_bad} min={float(np.min(finite_probs)):.6f} max={float(np.max(finite_probs)):.6f}",
                    )
                )
        else:
            metrics["cancel_probability_min"] = None
            metrics["cancel_probability_max"] = None
    else:
        metrics["cancel_probability_nonfinite_count"] = 0
        metrics["cancel_probability_min"] = None
        metrics["cancel_probability_max"] = None

    expected_flags = derive_cancellation_flags(probs, threshold_value)
    if cancellation_flags is None:
        flags = expected_flags
        explicit_flags = False
    else:
        explicit_flags = True
        try:
            raw_flags = np.asarray(cancellation_flags, dtype=float)
        except (TypeError, ValueError):
            flags = None
            reasons.append(
                GateReason(
                    "cancel_flags_not_binary",
                    "cancellation flags are not numeric binary values",
                )
            )
        else:
            if len(raw_flags) != len(probs):
                reasons.append(
                    GateReason(
                        "cancel_flag_length_mismatch",
                        f"flags={len(raw_flags)} probabilities={len(probs)}",
                    )
                )
                flags = None
            else:
                finite_flags = np.isfinite(raw_flags)
                binary_mask = finite_flags & np.isin(raw_flags, [0.0, 1.0])
                if not binary_mask.all():
                    flags = None
                    reasons.append(
                        GateReason(
                            "cancel_flags_not_binary",
                            f"invalid_count={int((~binary_mask).sum())} values={sorted(set(raw_flags[~binary_mask].tolist()), key=str)!r}",
                        )
                    )
                else:
                    flags = raw_flags.astype(int)

    if flags is not None:
        if len(flags) != len(expected_flags):
            reasons.append(
                GateReason(
                    "cancel_flag_comparison_length_mismatch",
                    f"flags={len(flags)} probabilities={len(expected_flags)}",
                )
            )
        else:
            metrics["cancel_flag_positive_count"] = int(flags.sum())
            metrics["cancel_flag_zero_count"] = int(len(flags) - flags.sum())
            metrics["cancel_flags_explicit"] = bool(explicit_flags)
            mismatch_mask = flags != expected_flags
            metrics["cancel_flag_threshold_mismatch_count"] = int(
                mismatch_mask.sum()
            )
            if mismatch_mask.any():
                reasons.append(
                    GateReason(
                        "cancel_flags_threshold_mismatch",
                        f"count={int(mismatch_mask.sum())} threshold={threshold_value:.6f}",
                    )
                )

    return _result("output_quality", reasons, metrics)


def output_quality_gate(
    test: pd.DataFrame,
    eta_pipeline: Any,
    cancel_pipeline: Any,
    threshold: float,
    *,
    cancellation_flags: Sequence[Any] | np.ndarray | None = None,
) -> GateResult:
    """Gate 3: use frozen model predictions with the saved threshold rule."""
    reasons: list[GateReason] = []
    try:
        eta_predictions = np.asarray(eta_pipeline.predict(test), dtype=float)
    except Exception as exc:
        return _result(
            "output_quality",
            [
                GateReason(
                    "eta_prediction_failed",
                    f"{type(exc).__name__}: {exc}",
                )
            ],
            {"threshold": float(threshold), "test_rows": int(len(test))},
        )
    probs, extraction_error = _extract_positive_probabilities(cancel_pipeline, test)
    if extraction_error is not None or probs is None:
        return _result(
            "output_quality",
            [
                GateReason(
                    "cancel_probability_extraction_failed",
                    extraction_error or "positive-class probabilities unavailable",
                )
            ],
            {"threshold": float(threshold), "test_rows": int(len(test))},
        )
    result = evaluate_output_quality(
        eta_predictions,
        probs,
        threshold,
        cancellation_flags=cancellation_flags,
    )
    result.metrics["test_rows"] = int(len(test))
    result.reasons.extend(reasons)
    result.passed = not result.reasons
    return result


def aggregate_exit_status(results: Sequence[GateResult]) -> int:
    """Return 0 only when at least one gate exists and every gate passes."""
    if not results:
        return 1
    return 0 if all(result.passed for result in results) else 1


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def format_gate_result(result: GateResult) -> str:
    lines = [
        f"[{'PASS' if result.passed else 'FAIL'}] {result.name}",
        "  measurements="
        + json.dumps(_json_safe(result.metrics), sort_keys=True),
    ]
    if result.reasons:
        for reason in result.reasons:
            lines.append(f"  failure_reason={reason.code}: {reason.message}")
    else:
        lines.append("  failure_reasons=none")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Part E Task 3 predictive-model release gates."
    )
    parser.add_argument("--demo-failure", action="store_true")
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--test", type=Path, default=TEST_PATH)
    parser.add_argument("--eta-model", type=Path, default=ETA_MODEL_PATH)
    parser.add_argument("--cancel-model", type=Path, default=CANCEL_MODEL_PATH)
    parser.add_argument("--threshold", type=Path, default=CANCEL_THRESHOLD_PATH)
    parser.add_argument(
        "--minority-threshold",
        type=float,
        default=DEFAULT_MINORITY_CLASS_SHARE,
    )
    args = parser.parse_args(argv)

    train = load_orders_csv(args.train)
    test = load_orders_csv(args.test)
    pipelines = load_frozen_pipelines(args.eta_model, args.cancel_model)
    threshold = load_cancel_threshold(args.threshold)

    train_for_data_gate = train
    if args.demo_failure:
        train_for_data_gate = train.copy(deep=True)
        train_for_data_gate["items"] = 1

    data_result = data_quality_gate(
        train_for_data_gate,
        pipelines,
        minority_threshold=args.minority_threshold,
    )
    if args.demo_failure and not any(
        reason.code == "constant_feature_after_preprocessing"
        for reason in data_result.reasons
    ):
        raise RuntimeError(
            "demo failure mutation did not trigger the constant-feature gate"
        )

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
    results = [data_result, performance_result, output_result]
    exit_status = aggregate_exit_status(results)

    print("=== Part E Task 3 release gates ===")
    print(f"mode={'demo_failure' if args.demo_failure else 'normal'}")
    if args.demo_failure:
        print("in_memory_mutation=training copy: items set to constant 1")
    for result in results:
        print(format_gate_result(result))
    print(
        f"overall={'PASS' if exit_status == 0 else 'FAIL'} "
        f"exit_status={exit_status}"
    )
    return exit_status


if __name__ == "__main__":
    raise SystemExit(main())

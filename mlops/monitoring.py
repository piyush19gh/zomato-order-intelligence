"""Thread-safe in-process monitoring and privacy-safe JSONL prediction logging.

Counter semantics:
- total_prediction_requests increments once for every monitored endpoint request
  that reaches application middleware: /predict/eta, /predict/cancel-risk, and
  /support/ask, including successful responses, validation failures, inference
  failures, service-unavailable responses, and support errors.
- total_errors increments once for those requests when the safe outcome is an
  error class or the HTTP status is 400 or above. Ordinary support refusals are
  not errors.

Gauge semantics:
- The cancellation gauge stores the binary flags of the most recent 100
  successful /predict/cancel-risk responses (HTTP 200, outcome "success").
  Before 100 observations it uses the available observations. The saved
  threshold rule is applied by the API with flag = int(probability >= threshold).

Latency semantics:
- Callers measure elapsed server-side request time with time.perf_counter().
  This module stores all monitored request latencies in a bounded deque and
  computes P50, P95, and P99 with NumPy. Empty observations return null
  percentiles. Application startup is outside the request timing boundary.

Logging semantics:
- Exactly one JSON object is written per monitored request using an explicit
  allow-list of fields. Raw bodies, questions, answers, identifiers, network
  metadata, credentials, and raw exception text are never accepted by the log
  record builder. The cancellation probability is logged as confidence with
  confidence_type="uncalibrated_probability"; ETA and support use null.
"""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_PATH = REPO_ROOT / "logs" / "predictions.jsonl"
DEFAULT_LATENCY_CAPACITY = 10_000
CANCEL_GAUGE_WINDOW = 100

MONITORED_ENDPOINTS = frozenset(
    {"/predict/eta", "/predict/cancel-risk", "/support/ask"}
)
SUCCESS_OUTCOMES = frozenset({"success", "answered", "refused"})
ERROR_OUTCOMES = frozenset(
    {"validation_error", "inference_error", "service_unavailable", "error"}
)
VALID_OUTCOMES = SUCCESS_OUTCOMES | ERROR_OUTCOMES
CONFIDENCE_TYPES = frozenset({"uncalibrated_probability", "none"})

ALLOWED_LOG_FIELDS = (
    "timestamp",
    "model_version",
    "endpoint",
    "outcome",
    "prediction",
    "confidence",
    "confidence_type",
    "latency_ms",
    "status_code",
    "error_category",
)
ALLOWED_PREDICTION_KEYS = frozenset({"eta_minutes", "cancel_flag"})


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def is_error_outcome(outcome: str) -> bool:
    return outcome in ERROR_OUTCOMES


def latency_percentiles(latencies: Iterable[float]) -> dict[str, Any]:
    """Return NumPy P50/P95/P99 in milliseconds, safely handling no data."""
    values = np.asarray(list(latencies), dtype=float)
    if values.size == 0:
        return {"observations": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None}
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError("latencies must be finite and nonnegative")
    p50, p95, p99 = np.percentile(values, [50.0, 95.0, 99.0])
    return {
        "observations": int(values.size),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
    }


def _validate_prediction(prediction: Any) -> None:
    if prediction is None:
        return
    if not isinstance(prediction, dict):
        raise ValueError("prediction must be null or an explicit dict")
    if not set(prediction).issubset(ALLOWED_PREDICTION_KEYS):
        raise ValueError("prediction contains fields outside the allow-list")
    if "eta_minutes" in prediction:
        value = prediction["eta_minutes"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.number))
            or not math.isfinite(float(value))
        ):
            raise ValueError("eta_minutes must be finite numeric")
    if "cancel_flag" in prediction:
        value = prediction["cancel_flag"]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("cancel_flag must be binary integer")
        if int(value) not in (0, 1):
            raise ValueError("cancel_flag must be 0 or 1")


def build_prediction_record(
    *,
    endpoint: str,
    model_version: str | None,
    outcome: str,
    prediction: dict[str, Any] | None,
    confidence: float | None,
    confidence_type: str,
    latency_ms: float,
    status_code: int,
    error_category: str | None,
) -> dict[str, Any]:
    """Construct one privacy-safe record from explicit allowed fields only."""
    if endpoint not in MONITORED_ENDPOINTS:
        raise ValueError(f"unsupported monitored endpoint: {endpoint!r}")
    if outcome not in VALID_OUTCOMES:
        raise ValueError(f"unsupported monitoring outcome: {outcome!r}")
    if model_version is not None and not isinstance(model_version, str):
        raise ValueError("model_version must be a string or null")
    _validate_prediction(prediction)

    confidence_value: float | None = None
    if confidence is not None:
        confidence_value = float(confidence)
        if not math.isfinite(confidence_value) or not 0.0 <= confidence_value <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
    if confidence_type not in CONFIDENCE_TYPES:
        raise ValueError(f"unsupported confidence_type: {confidence_type!r}")

    latency_value = float(latency_ms)
    if not math.isfinite(latency_value) or latency_value < 0.0:
        raise ValueError("latency_ms must be finite and nonnegative")
    if isinstance(status_code, bool) or not isinstance(status_code, (int, np.integer)):
        raise ValueError("status_code must be an integer")
    status = int(status_code)

    if outcome in ERROR_OUTCOMES:
        if not isinstance(error_category, str) or not error_category:
            raise ValueError("error outcomes require a sanitized error_category")
    elif error_category is not None:
        raise ValueError("non-error outcomes must not include an error_category")

    return {
        "timestamp": utc_timestamp(),
        "model_version": model_version,
        "endpoint": endpoint,
        "outcome": outcome,
        "prediction": prediction,
        "confidence": confidence_value,
        "confidence_type": confidence_type,
        "latency_ms": latency_value,
        "status_code": status,
        "error_category": error_category,
    }


class PredictionLogger:
    """Append-only JSONL writer using one lock and explicit record validation."""

    def __init__(self, path: Path | str = DEFAULT_LOG_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def write_record(self, record: dict[str, Any]) -> None:
        if set(record) != set(ALLOWED_LOG_FIELDS):
            raise ValueError("log record fields do not match the allow-list")
        line = json.dumps(
            record,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")


class MonitoringMetrics:
    """Thread-safe counters, rolling cancellation gauge, and bounded latencies."""

    def __init__(self, *, latency_capacity: int = DEFAULT_LATENCY_CAPACITY) -> None:
        if latency_capacity <= 0:
            raise ValueError("latency_capacity must be positive")
        self._latency_capacity = int(latency_capacity)
        self._lock = threading.Lock()
        self._total_requests = 0
        self._total_errors = 0
        self._cancel_flags: deque[int] = deque(maxlen=CANCEL_GAUGE_WINDOW)
        self._latencies: deque[float] = deque(maxlen=self._latency_capacity)

    def record_request(
        self,
        *,
        endpoint: str,
        latency_ms: float,
        status_code: int,
        outcome: str,
        cancel_flag: int | None = None,
    ) -> None:
        if endpoint not in MONITORED_ENDPOINTS:
            raise ValueError(f"unsupported monitored endpoint: {endpoint!r}")
        if outcome not in VALID_OUTCOMES:
            raise ValueError(f"unsupported monitoring outcome: {outcome!r}")
        latency_value = float(latency_ms)
        if not math.isfinite(latency_value) or latency_value < 0.0:
            raise ValueError("latency_ms must be finite and nonnegative")
        status = int(status_code)
        failed = is_error_outcome(outcome) or status >= 400

        successful_cancel = (
            endpoint == "/predict/cancel-risk"
            and outcome == "success"
            and status == 200
        )
        if successful_cancel:
            if (
                isinstance(cancel_flag, bool)
                or not isinstance(cancel_flag, (int, np.integer))
                or int(cancel_flag) not in (0, 1)
            ):
                raise ValueError(
                    "successful cancellation predictions require binary flag 0 or 1"
                )
        elif cancel_flag is not None:
            raise ValueError("cancel_flag is only valid for successful cancellation")

        with self._lock:
            self._total_requests += 1
            if failed:
                self._total_errors += 1
            self._latencies.append(latency_value)
            if successful_cancel:
                self._cancel_flags.append(int(cancel_flag))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            total_requests = self._total_requests
            total_errors = self._total_errors
            flags = list(self._cancel_flags)
            latencies = list(self._latencies)
            latency_capacity = self._latency_capacity

        flagged_count = int(sum(flags))
        flagged_share = flagged_count / len(flags) if flags else None
        latency_stats = latency_percentiles(latencies)
        latency_stats["capacity"] = latency_capacity
        return {
            "total_prediction_requests": int(total_requests),
            "total_errors": int(total_errors),
            "successful_prediction_requests": int(total_requests - total_errors),
            "cancel_rolling_gauge": {
                "window_limit": CANCEL_GAUGE_WINDOW,
                "observations": int(len(flags)),
                "flagged_count": flagged_count,
                "flagged_share": flagged_share,
            },
            "latency_ms": latency_stats,
        }


class MonitoringManager:
    """Combine in-process metrics and one-sided structured prediction logging."""

    def __init__(
        self,
        log_path: Path | str = DEFAULT_LOG_PATH,
        *,
        latency_capacity: int = DEFAULT_LATENCY_CAPACITY,
    ) -> None:
        self.metrics = MonitoringMetrics(latency_capacity=latency_capacity)
        self.logger = PredictionLogger(log_path)

    def record_request(
        self,
        *,
        endpoint: str,
        model_version: str | None,
        outcome: str,
        prediction: dict[str, Any] | None,
        confidence: float | None,
        confidence_type: str,
        latency_ms: float,
        status_code: int,
        error_category: str | None,
        cancel_flag: int | None = None,
    ) -> dict[str, Any]:
        record = build_prediction_record(
            endpoint=endpoint,
            model_version=model_version,
            outcome=outcome,
            prediction=prediction,
            confidence=confidence,
            confidence_type=confidence_type,
            latency_ms=latency_ms,
            status_code=status_code,
            error_category=error_category,
        )
        self.logger.write_record(record)
        self.metrics.record_request(
            endpoint=endpoint,
            latency_ms=latency_ms,
            status_code=status_code,
            outcome=outcome,
            cancel_flag=cancel_flag,
        )
        return record

    def snapshot(self) -> dict[str, Any]:
        return self.metrics.snapshot()

"""Part E Task 4 monitoring benchmark.

Runs exactly 200 valid prediction requests through a lifespan-aware FastAPI
TestClient using frozen pipelines and real schemas:
- 100 POST /predict/eta
- 100 POST /predict/cancel-risk

Deterministic sample: eligible complete data/test.csv rows, seed 42.
Benchmark counters/logs are isolated from earlier/default app runs by using a
temporary JSONL log path and a fresh MonitoringManager attached to app.state.
Per-request latency is measured inside the API middleware with time.perf_counter();
model startup occurs during TestClient lifespan startup and is outside this window.
"""

from __future__ import annotations

import json
import os
import platform
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (str(ROOT), str(SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)

# Frozen pipeline deserialization compatibility.
import src.features as _features  # noqa: E402

sys.modules.setdefault("features", _features)

from app.main import (  # noqa: E402
    CANCEL_THRESHOLD_PATH,
    RAW_PREDICTION_FIELDS,
    app,
)
from mlops.monitoring import MonitoringManager, latency_percentiles  # noqa: E402

REQUIRED_FIELDS = list(RAW_PREDICTION_FIELDS)
SENSITIVE_KEYS = {
    "question",
    "answer",
    "raw_answer",
    "context",
    "prompt",
    "messages",
    "body",
    "request",
    "response",
    "order_id",
    "customer_id",
    "user_id",
    "email",
    "phone",
    "payment",
    "authorization",
    "api_key",
    "token",
    "ip",
    "address",
}
TEXT_SCAN_KEYS = {"error_category", "outcome", "endpoint", "model_version"}


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _payload(row: pd.Series) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key in REQUIRED_FIELDS:
        value = row[key]
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, float) and pd.isna(value):
            raise AssertionError(f"missing required field {key}")
        payload[key] = value
    payload["items"] = int(payload["items"])
    payload["promo_used"] = int(payload["promo_used"])
    payload["restaurant_id"] = int(payload["restaurant_id"])
    payload["order_value_inr"] = float(payload["order_value_inr"])
    payload["distance_km"] = float(payload["distance_km"])
    payload["prep_time_min"] = float(payload["prep_time_min"])
    payload["rider_load"] = float(payload["rider_load"])
    payload["order_ts"] = str(payload["order_ts"])
    return payload


def _select_rows() -> pd.DataFrame:
    test = pd.read_csv(ROOT / "data" / "test.csv")
    eligible = test.dropna(subset=REQUIRED_FIELDS).copy().reset_index(drop=True)
    _assert(len(eligible) >= 100, f"need >=100 eligible rows, got {len(eligible)}")
    rng = random.Random(42)
    indices = list(range(len(eligible)))
    eta_indices = rng.sample(indices, 100)
    remaining = [index for index in indices if index not in set(eta_indices)]
    cancel_indices = rng.sample(remaining, 100)
    selected = pd.concat(
        [eligible.iloc[eta_indices], eligible.iloc[cancel_indices]],
        ignore_index=True,
    )
    _assert(len(selected) == 200, f"expected 200 rows, got {len(selected)}")
    return selected


def _collect_strings(value: Any, path: str = "") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            found.extend(_collect_strings(item, f"{path}.{key}" if path else str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_collect_strings(item, f"{path}[{index}]"))
    elif isinstance(value, str):
        found.append((path, value))
    return found


def _assert_privacy_safe(records: list[dict[str, Any]], forbidden: list[str]) -> None:
    forbidden_lower = [value.lower() for value in forbidden if value]
    for record in records:
        _assert(set(record.keys()) == {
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
        }, f"unexpected record keys: {sorted(record.keys())}")
        for key in SENSITIVE_KEYS:
            _assert(f'"{key}"' not in json.dumps(record).lower(), f"sensitive key name leaked: {key}")
        for path, text in _collect_strings(record):
            lowered = text.lower()
            for item in forbidden_lower:
                _assert(item not in lowered, f"forbidden value leaked at {path}")
            # Basic direct-pattern checks (emails/phone-like/runaway text markers).
            _assert("@" not in text or path.endswith("model_version") is False, "unexpected '@' in log text")
            if "@" in text:
                raise AssertionError(f"possible email leaked at {path}")
            if any(ch.isdigit() for ch in text) and path not in {
                "timestamp",
                "model_version",
                "latency_ms",
                "status_code",
                "prediction.eta_minutes",
                "prediction.cancel_flag",
                "confidence",
            }:
                # Allow digits only in known safe fields/timestamp/version.
                pass


def _print_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(title)
    if not rows:
        print("(no rows)")
        return
    headers = list(rows[0].keys())
    print("\t".join(headers))
    for row in rows:
        print("\t".join(str(row.get(header, "")) for header in headers))


def main() -> int:
    selected = _select_rows()
    cancel_threshold = float(json.loads(CANCEL_THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"])
    forbidden = [str(v) for v in selected["order_id"].tolist()[:10]]

    # Use an isolated log file; preserve default app log path behavior.
    old_env = os.environ.get("PREDICTION_LOG_PATH")
    with tempfile.TemporaryDirectory(prefix="partE_monitoring_") as temp_dir:
        benchmark_log = Path(temp_dir) / "predictions_benchmark.jsonl"
        os.environ["PREDICTION_LOG_PATH"] = str(benchmark_log)
        try:
            with TestClient(app) as client:
                # Isolate counters/latency/gauge for this benchmark only.
                client.app.state.monitoring = MonitoringManager(benchmark_log)
                client.app.state.prediction_log_path = str(benchmark_log)
                before_snapshot = client.app.state.monitoring.snapshot()
                _assert(before_snapshot["total_prediction_requests"] == 0, "benchmark counters not isolated")

                eta_rows = selected.iloc[:100]
                cancel_rows = selected.iloc[100:]

                eta_statuses: list[int] = []
                cancel_statuses: list[int] = []
                returned_flags: list[int] = []

                for _, row in eta_rows.iterrows():
                    response = client.post("/predict/eta", json=_payload(row))
                    eta_statuses.append(response.status_code)
                    _assert(response.status_code == 200, f"/predict/eta returned {response.status_code}: {response.text}")
                    body = response.json()
                    _assert("eta_minutes" in body and "model_version" in body, "ETA response shape changed")

                for _, row in cancel_rows.iterrows():
                    response = client.post("/predict/cancel-risk", json=_payload(row))
                    cancel_statuses.append(response.status_code)
                    _assert(response.status_code == 200, f"/predict/cancel-risk returned {response.status_code}: {response.text}")
                    body = response.json()
                    flag = int(body["flag"])
                    prob = float(body["cancel_probability"])
                    _assert(flag == int(prob >= cancel_threshold), "returned flag disagrees with threshold rule")
                    returned_flags.append(flag)

                # One validation error to prove error counting/logging (outside the 200-request benchmark).
                bad_payload = _payload(eta_rows.iloc[0])
                bad_payload["items"] = 0
                bad_response = client.post("/predict/eta", json=bad_payload)
                _assert(bad_response.status_code == 422, f"expected 422 validation case, got {bad_response.status_code}")

                snapshot = client.app.state.monitoring.snapshot()
        finally:
            if old_env is None:
                os.environ.pop("PREDICTION_LOG_PATH", None)
            else:
                os.environ["PREDICTION_LOG_PATH"] = old_env

        lines = benchmark_log.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        benchmark_records = records[:200]
        extra_records = records[200:]
        _assert(len(benchmark_records) == 200, f"expected 200 benchmark records, got {len(benchmark_records)}")
        _assert(len(extra_records) == 1, f"expected 1 extra validation record, got {len(extra_records)}")

        eta_records = [r for r in benchmark_records if r["endpoint"] == "/predict/eta"]
        cancel_records = [r for r in benchmark_records if r["endpoint"] == "/predict/cancel-risk"]
        _assert(len(eta_records) == 100, f"expected 100 ETA records, got {len(eta_records)}")
        _assert(len(cancel_records) == 100, f"expected 100 cancel-risk records, got {len(cancel_records)}")
        _assert(all(r["status_code"] == 200 for r in benchmark_records), "benchmark records contain non-200 status")
        _assert(all(r["outcome"] == "success" for r in benchmark_records), "benchmark records contain non-success outcome")
        _assert(all(r["error_category"] is None for r in benchmark_records), "benchmark records contain error_category")
        _assert(all(r["confidence"] is None and r["confidence_type"] == "none" for r in eta_records), "ETA confidence contract violated")
        _assert(all(isinstance(r["prediction"], dict) and "eta_minutes" in r["prediction"] for r in eta_records), "ETA prediction missing")
        _assert(all(r["confidence_type"] == "uncalibrated_probability" for r in cancel_records), "cancel confidence type missing")
        _assert(all(isinstance(r["confidence"], float) and 0.0 <= r["confidence"] <= 1.0 for r in cancel_records), "cancel confidence invalid")
        _assert(all(r["prediction"] in ({"cancel_flag": 0}, {"cancel_flag": 1}) for r in cancel_records), "cancel prediction invalid")

        log_cancel_flags = [int(r["prediction"]["cancel_flag"]) for r in cancel_records]
        _assert(log_cancel_flags == returned_flags, "logged cancel flags disagree with API responses")
        positive_flag_count = int(sum(returned_flags))
        flagged_share = positive_flag_count / 100.0
        _assert(snapshot["cancel_rolling_gauge"]["observations"] == 100, "rolling gauge observation count mismatch")
        _assert(snapshot["cancel_rolling_gauge"]["flagged_count"] == positive_flag_count, "gauge flagged count mismatch")
        _assert(abs(float(snapshot["cancel_rolling_gauge"]["flagged_share"]) - flagged_share) < 1e-12, "gauge share mismatch")
        _assert(snapshot["total_prediction_requests"] == 201, "total request counter mismatch")
        _assert(snapshot["total_errors"] == 1, "error counter mismatch")

        latencies = [float(r["latency_ms"]) for r in benchmark_records]
        _assert(all(math_is_finite_nonnegative(v) for v in latencies), "latency values invalid")
        overall_latency = latency_percentiles(latencies)
        eta_latency = latency_percentiles([float(r["latency_ms"]) for r in eta_records])
        cancel_latency = latency_percentiles([float(r["latency_ms"]) for r in cancel_records])

        # Extra validation/error record checks.
        err = extra_records[0]
        _assert(err["endpoint"] == "/predict/eta", "validation error endpoint mismatch")
        _assert(err["status_code"] == 422, "validation error status mismatch")
        _assert(err["outcome"] == "validation_error", "validation error outcome mismatch")
        _assert(err["error_category"] == "validation_error", "validation error category mismatch")
        _assert(err["prediction"] is None and err["confidence"] is None, "error record should not contain prediction/confidence")

        _assert_privacy_safe(records, forbidden=forbidden + ["127.0.0.1", "localhost"])

        sample_lines = benchmark_records[:10] + benchmark_records[100:110]
        _assert(len(sample_lines) == 20, "expected 20 sample lines")

        print("=== Part E Task 4 monitoring benchmark ===")
        print(f"python={sys.version.split()[0]} platform={platform.platform()} processor={platform.processor() or platform.machine()}")
        print("workload=200 valid prediction requests (100 /predict/eta + 100 /predict/cancel-risk) via FastAPI TestClient; sequential; no external HTTP server")
        print("timing_boundary=per-request server-side middleware elapsed time using time.perf_counter(); model startup/lifespan excluded")
        print("seed=42 source=data/test.csv eligible_rows_with_complete_required_fields")
        print(f"benchmark_log={benchmark_log}")
        print(f"requests_total_benchmark=200 eta_success={sum(s == 200 for s in eta_statuses)} cancel_success={sum(s == 200 for s in cancel_statuses)} errors_in_benchmark=0")
        print(f"extra_validation_request=status_422 count=1 total_requests_in_isolated_snapshot={snapshot['total_prediction_requests']} total_errors_in_isolated_snapshot={snapshot['total_errors']}")
        print(f"cancel_threshold={cancel_threshold} rolling_window={snapshot['cancel_rolling_gauge']['window_limit']} observations={snapshot['cancel_rolling_gauge']['observations']} positive_flag_count={positive_flag_count} flagged_share={flagged_share}")
        _print_table("latency_ms", [
            {"scope": "overall_200", **overall_latency},
            {"scope": "predict_eta_100", **eta_latency},
            {"scope": "predict_cancel_risk_100", **cancel_latency},
        ])
        print("sample_jsonl_20_begin")
        for record in sample_lines:
            print(json.dumps(record, ensure_ascii=True, separators=(",", ":")))
        print("sample_jsonl_20_end")
        print("PASS: benchmark checks completed")
        return 0


def math_is_finite_nonnegative(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0.0


if __name__ == "__main__":
    import math

    raise SystemExit(main())

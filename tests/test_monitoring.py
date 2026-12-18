"""Focused checks for Part E Task 4 monitoring and structured logging."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.main import app  # noqa: E402
from mlops.monitoring import (  # noqa: E402
    MonitoringManager,
    build_prediction_record,
    latency_percentiles,
)


class _FakePipeline:
    def __init__(self, *, pred=None, proba=None):
        self.pred = pred
        self.proba = proba

    def predict(self, X):
        return np.array([self.pred], dtype=float)

    def predict_proba(self, X):
        p = float(self.proba)
        return np.array([[1.0 - p, p]], dtype=float)


def _valid_payload() -> dict:
    return {
        "order_ts": "2024-06-01 12:30:00",
        "city": "Pune",
        "items": 2,
        "order_value_inr": 450.0,
        "distance_km": 4.2,
        "prep_time_min": 15.0,
        "rider_load": 0.4,
        "weather": "clear",
        "payment_mode": "upi",
        "promo_used": 0,
        "restaurant_id": 101,
    }


def _install_fake_state(client: TestClient, log_path: Path) -> None:
    client.app.state.monitoring = MonitoringManager(log_path)
    client.app.state.prediction_log_path = str(log_path)
    client.app.state.eta_pipeline = _FakePipeline(pred=33.5)
    client.app.state.cancel_pipeline = _FakePipeline(proba=0.42)
    client.app.state.cancel_threshold = 0.09
    client.app.state.rag_threshold = 0.25
    client.app.state.cancel_threshold_config = {"threshold": 0.09}
    client.app.state.eta_model_version = "eta_pipeline-test"
    client.app.state.cancel_model_version = "cancel_pipeline-test"
    client.app.state.models_loaded = True


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_counter_accuracy_and_error_counting() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "predictions.jsonl"
        manager = MonitoringManager(log_path)
        manager.record_request(
            endpoint="/predict/eta",
            model_version="eta",
            outcome="success",
            prediction={"eta_minutes": 10.0},
            confidence=None,
            confidence_type="none",
            latency_ms=1.0,
            status_code=200,
            error_category=None,
        )
        manager.record_request(
            endpoint="/predict/eta",
            model_version="eta",
            outcome="validation_error",
            prediction=None,
            confidence=None,
            confidence_type="none",
            latency_ms=2.0,
            status_code=422,
            error_category="validation_error",
        )
        manager.record_request(
            endpoint="/support/ask",
            model_version="support",
            outcome="refused",
            prediction=None,
            confidence=None,
            confidence_type="none",
            latency_ms=3.0,
            status_code=200,
            error_category=None,
        )
        snap = manager.snapshot()
        assert snap["total_prediction_requests"] == 3
        assert snap["total_errors"] == 1
        assert snap["successful_prediction_requests"] == 2
        records = _read_jsonl(log_path)
        assert len(records) == 3
        assert records[1]["error_category"] == "validation_error"
        assert records[2]["outcome"] == "refused"


def test_rolling_gauge_and_eviction() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        manager = MonitoringManager(Path(tmp) / "predictions.jsonl")
        for i in range(100):
            manager.record_request(
                endpoint="/predict/cancel-risk",
                model_version="c",
                outcome="success",
                prediction={"cancel_flag": 1 if i < 30 else 0},
                confidence=0.5,
                confidence_type="uncalibrated_probability",
                latency_ms=float(i),
                status_code=200,
                error_category=None,
                cancel_flag=1 if i < 30 else 0,
            )
        snap = manager.snapshot()["cancel_rolling_gauge"]
        assert snap["observations"] == 100
        assert snap["flagged_count"] == 30
        assert abs(snap["flagged_share"] - 0.3) < 1e-12

        # Add 10 more flagged observations; oldest 10 (all flagged in first 30) should evict.
        for _ in range(10):
            manager.record_request(
                endpoint="/predict/cancel-risk",
                model_version="c",
                outcome="success",
                prediction={"cancel_flag": 1},
                confidence=0.9,
                confidence_type="uncalibrated_probability",
                latency_ms=1.0,
                status_code=200,
                error_category=None,
                cancel_flag=1,
            )
        snap2 = manager.snapshot()["cancel_rolling_gauge"]
        assert snap2["observations"] == 100
        assert snap2["flagged_count"] == 30  # 20 remaining old flagged + 10 new flagged
        assert abs(snap2["flagged_share"] - 0.3) < 1e-12


def test_latency_percentiles_and_empty_state() -> None:
    empty = latency_percentiles([])
    assert empty == {"observations": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None}
    values = [10, 20, 30, 40, 50]
    stats = latency_percentiles(values)
    assert stats["observations"] == 5
    assert abs(stats["p50_ms"] - np.percentile(values, 50)) < 1e-9
    assert abs(stats["p95_ms"] - np.percentile(values, 95)) < 1e-9
    assert abs(stats["p99_ms"] - np.percentile(values, 99)) < 1e-9


def test_jsonl_validity_and_privacy_safe_record() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "predictions.jsonl"
        manager = MonitoringManager(path)
        record = manager.record_request(
            endpoint="/predict/cancel-risk",
            model_version="cancel_pipeline-test",
            outcome="success",
            prediction={"cancel_flag": 1},
            confidence=0.123,
            confidence_type="uncalibrated_probability",
            latency_ms=4.5,
            status_code=200,
            error_category=None,
            cancel_flag=1,
        )
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed == record
        assert set(parsed.keys()) == {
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
        }
        dumped = json.dumps(parsed).lower()
        for forbidden in ["question", "answer", "order_id", "customer_id", "email", "phone", "token", "api_key", "authorization", "ip", "address"]:
            assert f'"{forbidden}"' not in dumped


def test_invalid_record_rejected() -> None:
    try:
        build_prediction_record(
            endpoint="/predict/eta",
            model_version="eta",
            outcome="success",
            prediction={"eta_minutes": 1.0, "customer_id": 123},
            confidence=None,
            confidence_type="none",
            latency_ms=1.0,
            status_code=200,
            error_category=None,
        )
    except ValueError as exc:
        assert "allow-list" in str(exc)
    else:
        raise AssertionError("expected ValueError for unexpected prediction field")


def test_app_logs_one_record_per_request_and_validation_error() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "predictions.jsonl"
        with TestClient(app) as client:
            _install_fake_state(client, log_path)
            before = len(_read_jsonl(log_path))

            ok = client.post("/predict/eta", json=_valid_payload())
            assert ok.status_code == 200
            body = ok.json()
            assert body["eta_minutes"] == 33.5
            assert body["model_version"] == "eta_pipeline-test"

            bad = _valid_payload()
            bad["items"] = 0
            bad_resp = client.post("/predict/eta", json=bad)
            assert bad_resp.status_code == 422

            records = _read_jsonl(log_path)[before:]
            assert len(records) == 2
            assert records[0]["endpoint"] == "/predict/eta"
            assert records[0]["outcome"] == "success"
            assert records[0]["status_code"] == 200
            assert records[0]["prediction"] == {"eta_minutes": 33.5}
            assert records[0]["confidence"] is None
            assert records[1]["outcome"] == "validation_error"
            assert records[1]["status_code"] == 422
            assert records[1]["error_category"] == "validation_error"
            assert records[1]["prediction"] is None


def test_cancel_risk_logging_and_gauge_use_real_flag() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "predictions.jsonl"
        with TestClient(app) as client:
            _install_fake_state(client, log_path)
            before = len(_read_jsonl(log_path))
            resp = client.post("/predict/cancel-risk", json=_valid_payload())
            assert resp.status_code == 200
            body = resp.json()
            assert body["cancel_probability"] == 0.42
            assert body["flag"] == 1
            assert body["threshold"] == 0.09

            records = _read_jsonl(log_path)[before:]
            assert len(records) == 1
            rec = records[0]
            assert rec["endpoint"] == "/predict/cancel-risk"
            assert rec["prediction"] == {"cancel_flag": 1}
            assert rec["confidence"] == 0.42
            assert rec["confidence_type"] == "uncalibrated_probability"
            snap = client.app.state.monitoring.snapshot()["cancel_rolling_gauge"]
            assert snap["observations"] == 1
            assert snap["flagged_count"] == 1


def test_support_logging_without_question_or_answer(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "predictions.jsonl"

        def fake_guarded_answer(question, **kwargs):
            return {
                "answer": "Refunds take 5-7 working days.",
                "refused": False,
                "refused_reason": None,
                "sources": [{"doc_id": "policy-1"}],
                "guardrails": {"harmful_content": {"action": "allow"}, "injection": {"decision": "allow"}, "rag": {"skipped": False}},
            }

        monkeypatch.setattr("app.support_service.guarded_answer", fake_guarded_answer)
        with TestClient(app) as client:
            _install_fake_state(client, log_path)
            before = len(_read_jsonl(log_path))
            resp = client.post("/support/ask", json={"question": "Where is my order ORD123 and email test@example.com?"})
            assert resp.status_code == 200
            body = resp.json()
            assert body["refused"] is False
            assert "5-7" in (body["answer"] or "")

            records = _read_jsonl(log_path)[before:]
            assert len(records) == 1
            rec = records[0]
            assert rec["endpoint"] == "/support/ask"
            assert rec["outcome"] == "answered"
            assert rec["prediction"] is None
            assert rec["confidence"] is None
            assert rec["confidence_type"] == "none"
            dumped = json.dumps(rec)
            assert "ORD123" not in dumped
            assert "test@example.com" not in dumped
            assert "Where is my order" not in dumped
            assert "Refunds take 5-7" not in dumped
            assert "question" not in rec
            assert "answer" not in rec


def test_invalid_input_returns_422_and_existing_shape() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "predictions.jsonl"
        with TestClient(app) as client:
            _install_fake_state(client, log_path)
            payload = _valid_payload()
            payload["weather"] = "storm"
            resp = client.post("/predict/eta", json=payload)
            assert resp.status_code == 422
            body = resp.json()
            assert "detail" in body


def main() -> None:
    tests = [
        test_counter_accuracy_and_error_counting,
        test_rolling_gauge_and_eviction,
        test_latency_percentiles_and_empty_state,
        test_jsonl_validity_and_privacy_safe_record,
        test_invalid_record_rejected,
        test_app_logs_one_record_per_request_and_validation_error,
        test_cancel_risk_logging_and_gauge_use_real_flag,
        test_support_logging_without_question_or_answer,
        test_invalid_input_returns_422_and_existing_shape,
    ]
    failures = []
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except TypeError:
            # monkeypatch-style test not supported in plain runner
            if test.__name__ == "test_support_logging_without_question_or_answer":
                class _MP:
                    def setattr(self, target, value):
                        mod_name, attr = target.rsplit(".", 1)
                        mod = __import__(mod_name, fromlist=[attr])
                        self._orig = (mod, attr, getattr(mod, attr))
                        setattr(mod, attr, value)

                    def undo(self):
                        mod, attr, orig = self._orig
                        setattr(mod, attr, orig)

                mp = _MP()
                try:
                    test(mp)
                    mp.undo()
                    print(f"PASS {test.__name__}")
                except Exception as exc:
                    try:
                        mp.undo()
                    except Exception:
                        pass
                    failures.append((test.__name__, exc))
                    print(f"FAIL {test.__name__}: {exc}")
            else:
                raise
        except Exception as exc:
            failures.append((test.__name__, exc))
            print(f"FAIL {test.__name__}: {exc}")

    if failures:
        raise SystemExit(1)
    print(f"\nAll {len(tests)} Part E Task 4 monitoring checks passed.")


if __name__ == "__main__":
    main()

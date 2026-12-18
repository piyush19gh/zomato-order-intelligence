from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

# Ensure src.features is importable both as "src.features" and as "features"
# because the frozen joblib pipelines were serialized with build_features from
# the training-time module path.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)
import src.features as _features  # noqa: E402

sys.modules.setdefault("features", _features)

from app.schemas import (  # noqa: E402
    CancelRiskResponse,
    ETAResponse,
    PredictionRequest,
    RAW_PREDICTION_FIELDS,
    SupportAskRequest,
    SupportAskResponse,
)
from mlops.monitoring import DEFAULT_LOG_PATH, MONITORED_ENDPOINTS, MonitoringManager  # noqa: E402
from src.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES  # noqa: E402

MODELS_DIR = ROOT / "models"
ETA_MODEL_PATH = MODELS_DIR / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = MODELS_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
RAG_THRESHOLD_PATH = MODELS_DIR / "rag_threshold.json"

SUPPORT_UNAVAILABLE_REFUSAL = "I don't have information about that. Please contact support."


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _version(name: str, path: Path) -> str:
    # Stable, reproducible identifier derived from the saved artefact.
    return f"{name}-{_sha256(path)[:12]}"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure_build_features_first(pipeline: Any, label: str) -> None:
    if not hasattr(pipeline, "steps") or not pipeline.steps:
        raise RuntimeError(f"{label} is not a pipeline with steps")
    first_name, first_step = pipeline.steps[0]
    func = getattr(first_step, "func", None)
    kw_args = getattr(first_step, "kw_args", None) or {}
    if getattr(func, "__name__", None) != "build_features":
        raise RuntimeError(f"{label} first step is not build_features")
    if "freq_counts" not in kw_args:
        raise RuntimeError(f"{label} build_features step missing freq_counts")


def _feature_lists() -> dict[str, Any]:
    return {
        "raw_input_fields": RAW_PREDICTION_FIELDS,
        "engineered_numeric_features": NUMERIC_FEATURES,
        "engineered_categorical_features": CATEGORICAL_FEATURES,
        "engineered_feature_columns": FEATURE_COLUMNS,
        "notes": {
            "feature_engineering": "build_features() inside each saved pipeline creates engineered features and joins restaurant metadata; raw request fields are validated then passed as a single-row DataFrame.",
            "frequency_encoding": "restaurant_freq uses training-set freq_counts stored inside the saved FunctionTransformer step; never recomputed from request data.",
        },
    }


def _model_info(app: FastAPI) -> dict[str, Any]:
    state = app.state
    return {
        "eta_model": {
            "name": "eta_pipeline",
            "version": state.eta_model_version,
            "path": str(ETA_MODEL_PATH.relative_to(ROOT)),
            "type": type(state.eta_pipeline.named_steps.get("model", state.eta_pipeline)).__name__,
        },
        "cancel_risk_model": {
            "name": "cancel_pipeline",
            "version": state.cancel_model_version,
            "path": str(CANCEL_MODEL_PATH.relative_to(ROOT)),
            "type": type(state.cancel_pipeline.named_steps.get("model", state.cancel_pipeline)).__name__,
        },
        "cancel_threshold": {
            "path": str(CANCEL_THRESHOLD_PATH.relative_to(ROOT)),
            "threshold": state.cancel_threshold,
            "source": state.cancel_threshold_config,
        },
        "rag_threshold": {
            "path": str(RAG_THRESHOLD_PATH.relative_to(ROOT)),
            "threshold": state.rag_threshold,
        },
        "features": _feature_lists(),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load trusted local predictive artefacts once per application instance.
    eta_pipeline = joblib.load(ETA_MODEL_PATH)
    cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    _ensure_build_features_first(eta_pipeline, "eta_pipeline")
    _ensure_build_features_first(cancel_pipeline, "cancel_pipeline")

    cancel_threshold_config = _load_json(CANCEL_THRESHOLD_PATH)
    cancel_threshold = float(cancel_threshold_config["threshold"])

    rag_threshold = 0.25
    if RAG_THRESHOLD_PATH.exists():
        try:
            rag_threshold = float(_load_json(RAG_THRESHOLD_PATH).get("threshold", 0.25))
        except Exception:
            rag_threshold = 0.25

    log_path = Path(os.getenv("PREDICTION_LOG_PATH", str(DEFAULT_LOG_PATH)))
    app.state.monitoring = MonitoringManager(log_path)
    app.state.prediction_log_path = str(log_path)
    app.state.eta_pipeline = eta_pipeline
    app.state.cancel_pipeline = cancel_pipeline
    app.state.cancel_threshold = cancel_threshold
    app.state.cancel_threshold_config = cancel_threshold_config
    app.state.rag_threshold = rag_threshold
    app.state.eta_model_version = _version("eta_pipeline", ETA_MODEL_PATH)
    app.state.cancel_model_version = _version("cancel_pipeline", CANCEL_MODEL_PATH)
    app.state.models_loaded = True
    yield


app = FastAPI(title="Zomato Order Intelligence API", version="0.1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # Keep FastAPI/Pydantic 422 shape while avoiding internal object leakage.
    return JSONResponse(
        status_code=422,
        content={"detail": json.loads(json.dumps(exc.errors(), default=str))},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    # Preserve default FastAPI status/detail behavior for explicit HTTP errors.
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=exc.headers,
    )


def _status_error_category(status_code: int) -> str:
    if status_code in {400, 422}:
        return "validation_error"
    if status_code in {503, 504}:
        return "service_unavailable"
    return "inference_error"


def _support_model_version(app: FastAPI) -> str | None:
    try:
        from app.support_service import THRESHOLD_PATH as SUPPORT_THRESHOLD_PATH, load_threshold_config

        config = load_threshold_config(SUPPORT_THRESHOLD_PATH)
    except Exception:
        config = {"threshold": getattr(app.state, "rag_threshold", 0.25)}
    threshold = float(config.get("threshold", getattr(app.state, "rag_threshold", 0.25)))
    return f"support_guarded_rag_threshold_{threshold:.2f}"


def _support_outcome(result: dict[str, Any], status_code: int) -> tuple[str, str | None]:
    if status_code >= 500:
        return "error", "inference_error"
    if status_code >= 400:
        return "validation_error", "validation_error"
    guardrails = result.get("guardrail_decisions") or {}
    if guardrails.get("unavailable_resources"):
        return "service_unavailable", "service_unavailable"
    refused_reason = result.get("refused_reason")
    if isinstance(refused_reason, str) and refused_reason.startswith("rag_error:"):
        return "error", "inference_error"
    if bool(result.get("refused")):
        return "refused", None
    return "answered", None


@app.middleware("http")
async def monitoring_middleware(request: Request, call_next):
    endpoint = request.url.path
    if endpoint not in MONITORED_ENDPOINTS:
        return await call_next(request)

    start = time.perf_counter()
    outcome = "error"
    prediction = None
    confidence = None
    confidence_type = "none"
    status_code = 500
    error_category = "inference_error"
    cancel_flag = None
    model_version: str | None = None

    try:
        response = await call_next(request)
        status_code = response.status_code
        monitor = getattr(request.state, "monitor", None) or {}
        model_version = monitor.get("model_version")
        if endpoint == "/predict/cancel-risk":
            model_version = model_version or getattr(
                app.state, "cancel_model_version", "cancel_pipeline_unknown"
            )
        elif endpoint == "/predict/eta":
            model_version = model_version or getattr(
                app.state, "eta_model_version", "eta_pipeline_unknown"
            )
        else:
            model_version = model_version or _support_model_version(app)

        if status_code < 400:
            outcome = str(monitor.get("outcome") or "success")
            prediction = monitor.get("prediction")
            confidence = monitor.get("confidence")
            confidence_type = str(monitor.get("confidence_type") or "none")
            error_category = monitor.get("error_category")
            cancel_flag = monitor.get("cancel_flag")
        else:
            outcome = (
                "validation_error"
                if status_code in {400, 422}
                else "service_unavailable"
                if status_code in {503, 504}
                else "error"
            )
            error_category = _status_error_category(status_code)
    except Exception:
        status_code = 500
        outcome = "inference_error"
        error_category = "inference_error"
        if endpoint == "/predict/cancel-risk":
            model_version = getattr(app.state, "cancel_model_version", "cancel_pipeline_unknown")
        elif endpoint == "/predict/eta":
            model_version = getattr(app.state, "eta_model_version", "eta_pipeline_unknown")
        else:
            model_version = _support_model_version(app)
        latency_ms = (time.perf_counter() - start) * 1000.0
        monitor_manager = getattr(app.state, "monitoring", None)
        if monitor_manager is not None:
            try:
                monitor_manager.record_request(
                    endpoint=endpoint,
                    model_version=model_version,
                    outcome=outcome,
                    prediction=None,
                    confidence=None,
                    confidence_type="none",
                    latency_ms=latency_ms,
                    status_code=status_code,
                    error_category=error_category,
                    cancel_flag=None,
                )
            except Exception:
                pass
        raise

    latency_ms = (time.perf_counter() - start) * 1000.0
    monitor_manager = getattr(app.state, "monitoring", None)
    if monitor_manager is not None:
        try:
            monitor_manager.record_request(
                endpoint=endpoint,
                model_version=model_version,
                outcome=outcome,
                prediction=prediction,
                confidence=confidence,
                confidence_type=confidence_type,
                latency_ms=latency_ms,
                status_code=status_code,
                error_category=error_category,
                cancel_flag=cancel_flag,
            )
        except Exception:
            pass
    return response


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Zomato Order Intelligence API. See /health, /info, /predict/eta, /predict/cancel-risk, /support/ask."}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info(request: Request) -> dict[str, Any]:
    return _model_info(app)


def _predict_row(payload: PredictionRequest) -> pd.DataFrame:
    row = payload.to_model_row()
    # Build a single-row DataFrame with the exact raw columns.
    return pd.DataFrame([{k: row.get(k) for k in RAW_PREDICTION_FIELDS}])


@app.post("/predict/eta", response_model=ETAResponse)
def predict_eta(payload: PredictionRequest, request: Request) -> ETAResponse:
    if not getattr(app.state, "models_loaded", False):
        raise HTTPException(status_code=503, detail="Models are not loaded.")
    X = _predict_row(payload)
    pred = float(app.state.eta_pipeline.predict(X)[0])
    if not pd.notna(pred):
        raise HTTPException(status_code=500, detail="Prediction failed.")
    request.state.monitor = {
        "model_version": app.state.eta_model_version,
        "outcome": "success",
        "prediction": {"eta_minutes": pred},
        "confidence": None,
        "confidence_type": "none",
    }
    return ETAResponse(eta_minutes=pred, model_version=app.state.eta_model_version)


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(payload: PredictionRequest, request: Request) -> CancelRiskResponse:
    if not getattr(app.state, "models_loaded", False):
        raise HTTPException(status_code=503, detail="Models are not loaded.")
    X = _predict_row(payload)
    proba = app.state.cancel_pipeline.predict_proba(X)
    prob = float(proba[0, 1])
    if not pd.notna(prob):
        raise HTTPException(status_code=500, detail="Prediction failed.")
    threshold = float(app.state.cancel_threshold)
    flag = int(prob >= threshold)
    request.state.monitor = {
        "model_version": app.state.cancel_model_version,
        "outcome": "success",
        "prediction": {"cancel_flag": flag},
        "confidence": prob,
        "confidence_type": "uncalibrated_probability",
        "cancel_flag": flag,
    }
    return CancelRiskResponse(
        cancel_probability=prob,
        flag=flag,
        threshold=threshold,
        model_version=app.state.cancel_model_version,
    )


def _support_unavailable(reason: str) -> SupportAskResponse:
    # Exact assignment-permitted refusal string when required support resources
    # are unavailable. Do not expose raw internal exceptions.
    return SupportAskResponse(
        answer=SUPPORT_UNAVAILABLE_REFUSAL,
        refused=True,
        sources=[],
        guardrail_decisions={
            "unavailable_resources": True,
            "unavailable_reason": reason,
            "rag_skipped": True,
        },
    )


@app.post("/support/ask", response_model=SupportAskResponse)
def support_ask(payload: SupportAskRequest, request: Request) -> SupportAskResponse:
    # Reuse the approved guarded support service. Support resources (LLM, index)
    # are lazily initialized by that service; predictive endpoints remain usable
    # even if support resources are unavailable.
    try:
        from app.support_service import guarded_answer
    except Exception:
        response = _support_unavailable("support_service_import_failed")
        request.state.monitor = {
            "model_version": _support_model_version(app),
            "outcome": "service_unavailable",
            "prediction": None,
            "confidence": None,
            "confidence_type": "none",
        }
        return response

    try:
        result = guarded_answer(payload.question)
    except FileNotFoundError as e:
        # Missing index/threshold/prompt/model files etc.
        missing = Path(getattr(e, "filename", "") or "").name or "required_resource"
        response = _support_unavailable(f"missing_resource:{missing}")
        request.state.monitor = {
            "model_version": _support_model_version(app),
            "outcome": "service_unavailable",
            "prediction": None,
            "confidence": None,
            "confidence_type": "none",
        }
        return response
    except Exception as e:
        # Unexpected runtime/model errors are not silently hidden as ordinary
        # policy refusals; return explicit unavailable refusal for this endpoint.
        name = type(e).__name__
        if name in {"OSError", "RuntimeError", "EnvironmentError"}:
            response = _support_unavailable(f"support_runtime_error:{name}")
            request.state.monitor = {
                "model_version": _support_model_version(app),
                "outcome": "service_unavailable",
                "prediction": None,
                "confidence": None,
                "confidence_type": "none",
            }
            return response
        response = _support_unavailable(f"support_runtime_error:{name}")
        request.state.monitor = {
            "model_version": _support_model_version(app),
            "outcome": "service_unavailable",
            "prediction": None,
            "confidence": None,
            "confidence_type": "none",
        }
        return response

    guardrails = result.get("guardrails") or {}
    # Distinguish ordinary RAG policy refusal from unavailable resources.
    refused_reason = result.get("refused_reason")
    unavailable = isinstance(refused_reason, str) and refused_reason.startswith("rag_error:FileNotFoundError")
    if unavailable:
        response = _support_unavailable("missing_resource")
        request.state.monitor = {
            "model_version": _support_model_version(app),
            "outcome": "service_unavailable",
            "prediction": None,
            "confidence": None,
            "confidence_type": "none",
        }
        return response

    response = SupportAskResponse(
        answer=result.get("answer"),
        refused=bool(result.get("refused")),
        sources=list(result.get("sources") or []),
        guardrail_decisions=guardrails,
    )
    outcome, _ = _support_outcome(response.model_dump(), 200)
    request.state.monitor = {
        "model_version": _support_model_version(app),
        "outcome": outcome,
        "prediction": None,
        "confidence": None,
        "confidence_type": "none",
    }
    return response

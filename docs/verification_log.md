# Verification Log

## Part E Task 1 - FastAPI application (read-only verification evidence)

- Date (IST): 2026-12-17 08:46:00 UTC+05:30
- Branch/HEAD at verification: main / a621bda (working tree implementation in progress)
- Scope: accumulated verification evidence for Part E Tasks 1-6 in the working tree (API parity/validation, runtime contract, gates, monitoring, drift, fairness and responsible-AI artifacts). This historical section predates the final Docker rebuild; F3 evidence below records the completed rebuild. This log does not claim final repository submission/push.

### Environment / dependency checks

Commands:
```powershell
.\.venv\Scripts\python.exe -m pip show fastapi pydantic uvicorn httpx starlette
.\.venv\Scripts\python.exe -m pip install fastapi==0.115.6 starlette==0.41.3
.\.venv\Scripts\python.exe -m pip check
```

Result (actual):
- Installed for Task 1: `fastapi==0.115.6`, `starlette==0.41.3`
- Already present/compatible in venv: `pydantic==2.14.4`, `uvicorn==0.56.0`, `httpx==0.29.0`
- `python -m pip check`: `No broken requirements found.`
- FastAPI TestClient compatibility smoke: `200 {'ok': True}` / `TESTCLIENT_OK`

### API startup/model-loading verification

Command:
```powershell
$env:PYTHONPATH="E:\zomato-order-intelligence;E:\zomato-order-intelligence\src"
.\.venv\Scripts\python.exe -c "from fastapi.testclient import TestClient; from app.main import app;
with TestClient(app) as c:
    r=c.get('/info'); j=r.json(); print(r.status_code); print(j['eta_model']); print(j['cancel_risk_model']); print(j['cancel_threshold']['threshold'])"
```

Observed:
- `/info` status `200`
- ETA model: `eta_pipeline`, version `eta_pipeline-cb2dd05222c6`
- Cancel model: `cancel_pipeline`, version `cancel_pipeline-ba60682f4897`
- Frozen cancel threshold loaded: `0.09`
- Both saved pipelines confirmed first step: `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`

### Mandatory API checks (tests/api_checks.py)

Portable command (repository root; `PYTHONPATH=.` only):
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe tests\api_checks.py
```

Actual output:
```text
Loading weights: 100%|##########| 290/290 [00:00<00:00, 366.47it/s]
Loading weights: 100%|##########| 103/103 [00:00<00:00, 2776.11it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Loading weights: 100%|##########| 105/105 [00:00<00:00, 2996.03it/s]
=== Part E Task 1 API checks ===
startup_loaded_once: eta_pipeline_id=2567046212800 cancel_pipeline_id=2567046211696
cancel_threshold=0.09
Five-row offline vs API parity (data/test.csv rows with no missing required model inputs):
row	order_id	offline_eta	api_eta	eta_abs_diff	offline_cancel_prob	api_cancel_prob	cancel_abs_diff	threshold	api_flag
1	100005	56.606254005439375	56.606254005439375	0.0	0.054064466631260744	0.054064466631260744	0.0	0.09	0
2	100006	52.805447340961955	52.805447340961955	0.0	0.008706604619398347	0.008706604619398347	0.0	0.09	0
3	100008	52.30342162049639	52.30342162049639	0.0	0.10635255105893639	0.10635255105893639	0.0	0.09	1
4	100014	54.38527151409665	54.38527151409665	0.0	0.013929562889431119	0.013929562889431119	0.0	0.09	0
5	100017	58.84201849117678	58.84201849117678	0.0	0.020040304337274842	0.020040304337274842	0.0	0.09	0
max_eta_abs_diff=0.0
max_cancel_abs_diff=0.0
invalid_input_checks: items=0->422 invalid_weather->422 missing_weather->422
support_smoke: benign_refund_timeline=PASS injection_refused=PASS oos_similarity_refused=PASS
PASS: all Part E Task 1 API checks passed
```

Exit status: `0`

### Uvicorn command (local)

```powershell
$env:PYTHONPATH="E:\zomato-order-intelligence;E:\zomato-order-intelligence\src"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Notes / limitations

- API checks exercise real local guarded support flow; first run may download/load local HF models if not cached (weights load lines observed in output).
- `/support/ask` returns the exact refusal string with `refused=true` when required support resources are unavailable; predictive endpoints remain available.
- No model retraining, threshold tuning, RAG tuning, Docker/release-gate/monitoring changes performed.

## Part E Task 2 - Packaging and Docker (fallback path)

- Date (IST): 2026-03-17 (local execution context)
- Scope: Task 2 only. No dependency upgrades/reinstalls, no model retraining, no RAG tuning, no Docker install/system changes.

### Dependency / ignore checks

Commands:
```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.version.cuda); print('cpu_build=', '+cpu' in torch.__version__)"
```

Actual:
- `pip check`: `No broken requirements found.`
- Torch: `2.15.0+cpu`, CUDA `None`, `cpu_build=True`
- `requirements.txt` keeps pinned tested versions; `torch==2.15.0+cpu` remains CPU-only.
- `.gitignore` / `.dockerignore` minimally updated for env/secret exclusions; required runtime models/data/prompts/code remain included.

### Docker availability (actual)

Commands:
```powershell
docker --version
docker info
```

Actual output (failure / unavailable):
```text
docker : The term 'docker' is not recognized as the name of a cmdlet, function, script file, or operable program.
...
docker --version exited with command-not-found error
docker info exited with command-not-found error
```

Result: Docker is unavailable on this machine. Docker Desktop/WSL/virtualization were not installed or modified.

### Assignment fallback used (page 6)

- Dockerfile was created and retained.
- Docker image build could **not** be executed (Docker unavailable).
- No container run/health verification claimed.
- Same API run locally with Uvicorn and `/health` verified.

### Local Uvicorn fallback verification

Commands:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8002
Invoke-WebRequest -Uri http://127.0.0.1:8002/health -UseBasicParsing
```

Actual health response:
```text
STATUS=200
BODY={"status":"ok"}
```

### Dockerfile/runtime notes

- Dockerfile uses `python:3.12-slim`, copies `requirements.txt` first, installs with CPU PyTorch index + `--no-cache-dir`, sets `PYTHONPATH=/app:/app/src`, exposes 8000, starts `uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1`.
- No pretrained HF weights downloaded in image build. `chroma_store`/model caches not copied.
- `/support/ask` unavailable-resource behavior remains exact refusal + `refused=true` via existing support service fallback; predictive endpoints remain functional.

### Part E Task 2 follow-up - actual Docker runtime verification (Docker now available)

Historical note: the earlier fallback record above remains valid for the time when Docker was unavailable. After the user installed/verified Docker Desktop 4.103.0 / Docker Engine 29.10.2 (Linux `amd64` backend, WSL 3.0.5.0), actual container verification was executed successfully.

#### Preflight (actual)
```powershell
git status --short --branch
git rev-parse --short HEAD
docker --version
docker info --format '{{.ServerVersion}}|{{.OSType}}|{{.Architecture}}'
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda)"
```
Actual results:
- HEAD `a621bda`; expected Part E uncommitted files present; `README.md` preserved.
- Docker `29.10.2`, backend `linux|x86_64`.
- RAM `15.7 GB`; disk free `293.9 GB`; port `8000` free.
- `.venv` `pip check`: `No broken requirements found.`; torch `2.15.0+cpu None`.
- Frozen hashes before build: all MATCH.

#### Build (actual)
```powershell
docker build -t zomato-order-intelligence:local .
```
- Exit code: `0` (SUCCESS).
- Image: `zomato-order-intelligence:local`; size `3.2GB`; ID `5eeb51cf6b0c`.
- Existing Dockerfile used unchanged; no packaging corrections required.
- Build log included CPU PyTorch wheel `torch-2.15.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl`, pinned dependencies, required `app/src/guardrails/prompts/models` and two runtime data files, no pretrained model downloads.

#### Container run/health (actual)
```powershell
docker run --rm -d --name zomato-capstone -p 127.0.0.1:8000:8000 zomato-order-intelligence:local
docker ps --filter name=zomato-capstone
docker logs zomato-capstone
Invoke-WebRequest -Uri http://127.0.0.1:8000/health -UseBasicParsing
```
Actual:
- Container ID `4b812c926721f27f1d433bbac469eca09c8d568635070fe35f15f1cb30df2a84`.
- Uvicorn startup successful: `Application startup complete.` / `Uvicorn running on http://0.0.0.0:8000`.
- Health: HTTP `200`, body `{"status":"ok"}`.

#### API/prediction/CPU verification inside container (actual)
- `GET /info`: HTTP `200`; ETA version `eta_pipeline-cb2dd05222c6`, cancel version `cancel_pipeline-ba60682f4897`, cancel threshold `0.09`, RAG threshold `0.25`.
- `POST /predict/eta` on `data/test.csv` row `order_id=100005`: HTTP `200`, `eta_minutes=56.606254005439375` (offline `56.606254005439375`; abs diff `0.0`).
- `POST /predict/cancel-risk` same row: HTTP `200`, `cancel_probability=0.054064466631260744`, `flag=0`, `threshold=0.09`, `model_version=cancel_pipeline-ba60682f4897` (offline `0.054064466631260744`; abs diff `0.0`).
- `docker exec zomato-capstone python -c ...` => Python `3.12.16`, `torch 2.15.0+cpu`, CUDA available `False`, CUDA version `None`.
- `docker exec zomato-capstone python -m pip check` => `No broken requirements found.` (exit `0`).
- Image contents check: `/app/models` present; `/app/data` contains `help_center.json` and `restaurants.csv`; `/app/prompts` present; `CHROMA_ABSENT`; `HF_CACHE_ABSENT`.
- `/support/ask` intentionally not called; no heavyweight downloads triggered. In-image support resources are absent, so fallback returns exact refusal with `refused=true` as documented; predictive routes verified working.

#### Cleanup / integrity (actual)
```powershell
docker stop zomato-capstone
```
- Exit code `0`; only this task container stopped/removed via `--rm`; no `zomato-capstone` remains; image retained.
- Frozen model/dataset hashes re-verified after run: all MATCH.
- Existing `.venv` remains functional: `VENV_OK 2.15.0+cpu None 0.115.6`; `pip check` clean.
- `README.md` untouched during Task 2 follow-up (`SHA-256 c1c34c4eacc6ab9e80bf81b8e4a8bcae6dc908d9d56193b067a3624fd40d742b`).

## Part E Task 3 - Release gates (actual)

- Date (IST): 2026-12-17
- Scope: Task 3 only (`mlops/pipeline_gates.py`, `tests/test_pipeline_gates.py`, report/log evidence). No retraining/refitting/reserialization, dependency changes, API changes, Docker rebuild, README edits, or Task 4 work.
- `pytest` is not installed; focused tests use the repository's direct Python execution style.

### Normal release-gate CLI

Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m mlops.pipeline_gates
```

Actual output:
```text
=== Part E Task 3 release gates ===
mode=normal
[PASS] data_quality
  measurements={"class_counts": {"negative": 8942, "positive": 626}, "constant_features": [], "engineered_feature_counts": {"cancel_pipeline": 20, "eta_pipeline": 20}, "minority_class_share": 0.06542642140468227, "minority_class_share_threshold": 0.05, "missing_after_preprocessing_total": 0, "nonfinite_after_preprocessing_total": 0, "pipelines": {"cancel_pipeline": {"constant_features": [], "engineered_feature_count": 20, "missing_after_preprocessing": 0, "nonfinite_after_preprocessing": 0, "transformed_feature_count": 32}, "eta_pipeline": {"constant_features": [], "engineered_feature_count": 20, "missing_after_preprocessing": 0, "nonfinite_after_preprocessing": 0, "transformed_feature_count": 32}}, "rows": 9568, "target_values": [0, 1], "transformed_feature_counts": {"cancel_pipeline": 32, "eta_pipeline": 32}}
  failure_reasons=none
[PASS] model_performance
  measurements={"cancel_average_precision": 0.32952520471965807, "cancel_average_precision_prevalence_multiplier": 2.0, "cancel_positive_prevalence": 0.06563545150501672, "cancel_probability_count": 2392, "cancel_probability_max": 0.8397304403151573, "cancel_probability_min": 4.743497926535337e-05, "cancel_probability_nonfinite_count": 0, "cancel_required_average_precision": 0.13127090301003344, "eta_baseline_rmse": 14.749624085190185, "eta_prediction_count": 2392, "eta_rmse_baseline_ratio_limit": 0.7, "eta_rmse_reduction_pct": 66.6824022098606, "eta_rmse_to_baseline_ratio": 0.33317597790139414, "eta_test_rmse": 4.914220428261196, "eta_training_mean_baseline_minutes": 53.91660744147157, "test_rows": 2392}
  failure_reasons=none
[PASS] output_quality
  measurements={"cancel_flag_positive_count": 490, "cancel_flag_threshold_mismatch_count": 0, "cancel_flag_zero_count": 1902, "cancel_flags_explicit": false, "cancel_probability_count": 2392, "cancel_probability_max": 0.8397304403151573, "cancel_probability_min": 4.743497926535337e-05, "cancel_probability_nonfinite_count": 0, "eta_max": 140.09104524413576, "eta_min": 18.905404211709076, "eta_nonfinite_count": 0, "eta_nonpositive_count": 0, "eta_prediction_count": 2392, "test_rows": 2392, "threshold": 0.09}
  failure_reasons=none
overall=PASS exit_status=0
```

Process exit status: `0`.

### Intentional failing release-gate CLI

Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m mlops.pipeline_gates --demo-failure
```

Actual output:
```text
=== Part E Task 3 release gates ===
mode=demo_failure
in_memory_mutation=training copy: items set to constant 1
[FAIL] data_quality
  measurements={"class_counts": {"negative": 8942, "positive": 626}, "constant_features": ["cancel_pipeline:num__items", "eta_pipeline:num__items"], "engineered_feature_counts": {"cancel_pipeline": 20, "eta_pipeline": 20}, "minority_class_share": 0.06542642140468227, "minority_class_share_threshold": 0.05, "missing_after_preprocessing_total": 0, "nonfinite_after_preprocessing_total": 0, "pipelines": {"cancel_pipeline": {"constant_features": ["num__items"], "engineered_feature_count": 20, "missing_after_preprocessing": 0, "nonfinite_after_preprocessing": 0, "transformed_feature_count": 32}, "eta_pipeline": {"constant_features": ["num__items"], "engineered_feature_count": 20, "missing_after_preprocessing": 0, "nonfinite_after_preprocessing": 0, "transformed_feature_count": 32}}, "rows": 9568, "target_values": [0, 1], "transformed_feature_counts": {"cancel_pipeline": 32, "eta_pipeline": 32}}
  failure_reason=constant_feature_after_preprocessing: pipeline=eta_pipeline columns=['num__items']
  failure_reason=constant_feature_after_preprocessing: pipeline=cancel_pipeline columns=['num__items']
[PASS] model_performance
  measurements={"cancel_average_precision": 0.32952520471965807, "cancel_average_precision_prevalence_multiplier": 2.0, "cancel_positive_prevalence": 0.06563545150501672, "cancel_probability_count": 2392, "cancel_probability_max": 0.8397304403151573, "cancel_probability_min": 4.743497926535337e-05, "cancel_probability_nonfinite_count": 0, "cancel_required_average_precision": 0.13127090301003344, "eta_baseline_rmse": 14.749624085190185, "eta_prediction_count": 2392, "eta_rmse_baseline_ratio_limit": 0.7, "eta_rmse_reduction_pct": 66.6824022098606, "eta_rmse_to_baseline_ratio": 0.33317597790139414, "eta_test_rmse": 4.914220428261196, "eta_training_mean_baseline_minutes": 53.91660744147157, "test_rows": 2392}
  failure_reasons=none
[PASS] output_quality
  measurements={"cancel_flag_positive_count": 490, "cancel_flag_threshold_mismatch_count": 0, "cancel_flag_zero_count": 1902, "cancel_flags_explicit": false, "cancel_probability_count": 2392, "cancel_probability_max": 0.8397304403151573, "cancel_probability_min": 4.743497926535337e-05, "cancel_probability_nonfinite_count": 0, "eta_max": 140.09104524413576, "eta_min": 18.905404211709076, "eta_nonfinite_count": 0, "eta_nonpositive_count": 0, "eta_prediction_count": 2392, "test_rows": 2392, "threshold": 0.09}
  failure_reasons=none
overall=FAIL exit_status=1
```

Process exit status: `1`. The failing demonstration modified only an in-memory copy; frozen artifacts remained unchanged.

### Focused Task 3 checks

Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe tests\test_pipeline_gates.py
```

Actual output:
```text
PASS test_load_csv_preserves_literal_na
PASS test_valid_data_and_passing_gates
PASS test_constant_feature_rejection
PASS test_incorrect_feature_count
PASS test_missing_or_nonfinite_transformed_values
PASS test_nonbinary_or_missing_target
PASS test_minority_share_below_threshold_and_relaxation
PASS test_insufficient_model_performance
PASS test_invalid_probabilities
PASS test_nonpositive_eta_predictions
PASS test_invalid_cancellation_labels
PASS test_threshold_boundary_behavior
PASS test_output_gate_uses_predict_proba_not_default_predict
PASS test_correct_exit_status_aggregation

All 14 Part E Task 3 release-gate checks passed.
```

Process exit status: `0`.

### Post-implementation integrity and environment

Commands:
```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import sys, numpy, pandas, sklearn, joblib, torch; ..."
git status --short --branch
Get-FileHash -Algorithm SHA256 -LiteralPath <frozen files and README.md>
```

Actual results:
- `pip check`: `No broken requirements found.` (exit `0`).
- Imports: `python=3.12.10`, `numpy=2.5.5`, `pandas=3.1.2`, `sklearn=1.9.1`, `torch=2.15.0+cpu`, `cuda=False` (exit `0`).
- Frozen SHA-256 MATCH for all eight model/threshold/dataset artifacts:
  - `models/eta_pipeline.joblib`: `cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0`
  - `models/cancel_pipeline.joblib`: `ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab`
  - `models/cancel_threshold.json`: `76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27`
  - `models/rag_threshold.json`: `1415c1c84f89f9d1f70f429bdeee091619d1a8312a32c51c14faf9e487da032a`
  - `models/cancel_mlp.pt`: `24188d9dd3302e9c36de733e3df636682aa108affd86e06e16f136476524c5b8`
  - `data/train.csv`: `4492ba5574bcfd0f8540cc34d732dcbd7dcfe8293f82bfdc4157df09671a36f7`
  - `data/test.csv`: `69ed80d3ca0d6cac06a1677b003c76661a5ff71555124fc6e4e7b0a01e176cb8`
  - `data/restaurants.csv`: `0432b576c294cd89caa7018bc4f3784f820fd14f60fe67dc12f1a5459f7b36bd`
- `README.md` unchanged: `c1c34c4eacc6ab9e80bf81b8e4a8bcae6dc908d9d56193b067a3624fd40d742b`.
- Git status (`main...origin/main`, HEAD not changed): expected Task 1-2 modifications/untracked files, plus new untracked `mlops/pipeline_gates.py` and `tests/test_pipeline_gates.py`; no staged changes.

### Threshold rationale / limitations

The minority-class gate defaults to `0.05` but is configurable because naturally rare event types may require threshold relaxation to avoid rejecting valid rare-event models. Passing these predictive gates does not establish RAG safety, fairness, or unrestricted production readiness; Task 4 monitoring/logging was not implemented here.
## Part E Task 4 - Structured logging and metrics (actual)

- Date (IST): 2026-12-17
- Scope: Task 4 only. No dependency changes, no model retraining/RAG tuning, no Docker rebuild, no README changes, no Task 5 implementation.
- Existing `.venv` used; no new dependencies.

### Implementation
- Added `mlops/monitoring.py`: thread-safe `MonitoringManager`/`MonitoringMetrics`/`PredictionLogger`.
  - Counter semantics: `total_prediction_requests` increments once per monitored request reaching middleware (`/predict/eta`, `/predict/cancel-risk`, `/support/ask`), including success/validation/inference/service-unavailable/error responses. `total_errors` increments when outcome is an error class or HTTP status >= 400; ordinary support refusals are not errors.
  - Gauge: last 100 successful cancellation-risk responses only (`outcome=success`, HTTP 200), `deque(maxlen=100)`, uses available observations before 100; flag is actual API binary flag (`probability >= 0.09`).
  - Latency: per-request middleware `time.perf_counter()` elapsed ms (startup excluded), bounded deque, NumPy P50/P95/P99; empty => null percentiles.
- Integrated `app/main.py` middleware to write exactly one privacy-safe JSONL record per monitored request (no duplicate endpoint-layer writes). Explicit allow-list fields only: `timestamp, model_version, endpoint, outcome, prediction, confidence, confidence_type, latency_ms, status_code, error_category`.
- Privacy/safety: no raw bodies, question/answer text, IDs/personal identifiers, IPs, email/phone/payment details, auth headers/tokens/keys, or raw exception text. ETA confidence null; cancel confidence = uncalibrated probability; support confidence null (retrieval similarity not logged as calibrated confidence).
- Docker compatibility: added `COPY mlops ./mlops` to Dockerfile because app imports `mlops.monitoring`; logger creates log dir when needed. No image rebuild was performed during Task 4; the final F3 rebuild recorded below includes these imports.

### Focused tests / regressions

Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe tests\test_monitoring.py
```
Actual output (exit `0`):
```text
PASS test_counter_accuracy_and_error_counting
PASS test_rolling_gauge_and_eviction
PASS test_latency_percentiles_and_empty_state
PASS test_jsonl_validity_and_privacy_safe_record
PASS test_invalid_record_rejected
PASS test_app_logs_one_record_per_request_and_validation_error
PASS test_cancel_risk_logging_and_gauge_use_real_flag
PASS test_support_logging_without_question_or_answer
PASS test_invalid_input_returns_422_and_existing_shape

All 9 Part E Task 4 monitoring checks passed.
```

Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe tests\api_checks.py
```
Actual result (exit `0`): existing API parity/guardrail checks passed after Task 4 instrumentation, including startup-loaded-once identity, 5-row ETA/cancel parity (`max_eta_abs_diff=0.0`, `max_cancel_abs_diff=0.0`), invalid-input 422 checks, and real support smokes (`benign_refund_timeline=PASS injection_refused=PASS oos_similarity_refused=PASS`). HF local-model load warnings appeared during real support smoke as before.

### Simulated 200-request benchmark (actual)

Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe scripts\partE_monitoring_eval.py
```
Actual result (exit `0`):
```text
=== Part E Task 4 monitoring benchmark ===
python=3.12.10 platform=Windows-11-10.0.26300-SP0 processor=Intel64 Family 6 Model 191 Stepping 2, GenuineIntel
workload=200 valid prediction requests (100 /predict/eta + 100 /predict/cancel-risk) via FastAPI TestClient; sequential; no external HTTP server
timing_boundary=per-request server-side middleware elapsed time using time.perf_counter(); model startup/lifespan excluded
seed=42 source=data/test.csv eligible_rows_with_complete_required_fields
benchmark_log=C:\Users\Piyush\AppData\Local\Temp\partE_monitoring_93zahltb\predictions_benchmark.jsonl
requests_total_benchmark=200 eta_success=100 cancel_success=100 errors_in_benchmark=0
extra_validation_request=status_422 count=1 total_requests_in_isolated_snapshot=201 total_errors_in_isolated_snapshot=1
cancel_threshold=0.09 rolling_window=100 observations=100 positive_flag_count=24 flagged_share=0.24
latency_ms
scope	observations	p50_ms	p95_ms	p99_ms
overall_200	200	7.373149999921225	8.873925000011694	11.823011000314846
predict_eta_100	100	7.400899999993271	9.05428500011567	38.45489099994666
predict_cancel_risk_100	100	7.333250000101543	8.71645499994429	9.02717300008135
PASS: benchmark checks completed
```

Notes: benchmark counters/logs were isolated to a temporary JSONL path; default app log behavior preserved. Exactly one JSON record per request was verified (200 benchmark + 1 separate validation-error record). Cancel logged flags matched returned flags and threshold rule; latencies finite/nonnegative; privacy audit found no prohibited fields/values.

### 20 privacy-safe JSON log sample lines (actual benchmark output)

```json
{"timestamp":"2026-12-17T07:55:56.179Z","model_version":"eta_pipeline-cb2dd05222c6","endpoint":"/predict/eta","outcome":"success","prediction":{"eta_minutes":73.77475054239781},"confidence":null,"confidence_type":"none","latency_ms":38.43529999994644,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:56.196Z","model_version":"eta_pipeline-cb2dd05222c6","endpoint":"/predict/eta","outcome":"success","prediction":{"eta_minutes":62.03643900934011},"confidence":null,"confidence_type":"none","latency_ms":9.21169999992344,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:56.206Z","model_version":"eta_pipeline-cb2dd05222c6","endpoint":"/predict/eta","outcome":"success","prediction":{"eta_minutes":104.9805176638278},"confidence":null,"confidence_type":"none","latency_ms":7.273600000189617,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:56.211Z","model_version":"eta_pipeline-cb2dd05222c6","endpoint":"/predict/eta","outcome":"success","prediction":{"eta_minutes":50.68997449662489},"confidence":null,"confidence_type":"none","latency_ms":7.3394000000917,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:56.256Z","model_version":"eta_pipeline-cb2dd05222c6","endpoint":"/predict/eta","outcome":"success","prediction":{"eta_minutes":51.300226104122935},"confidence":null,"confidence_type":"none","latency_ms":40.3943999999683,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:56.264Z","model_version":"eta_pipeline-cb2dd05222c6","endpoint":"/predict/eta","outcome":"success","prediction":{"eta_minutes":44.05883109414025},"confidence":null,"confidence_type":"none","latency_ms":7.447200000115117,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:56.274Z","model_version":"eta_pipeline-cb2dd05222c6","endpoint":"/predict/eta","outcome":"success","prediction":{"eta_minutes":44.19753962662854},"confidence":null,"confidence_type":"none","latency_ms":7.5990999998793995,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:56.284Z","model_version":"eta_pipeline-cb2dd05222c6","endpoint":"/predict/eta","outcome":"success","prediction":{"eta_minutes":58.76848702813541},"confidence":null,"confidence_type":"none","latency_ms":8.92950000024939,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:56.292Z","model_version":"eta_pipeline-cb2dd05222c6","endpoint":"/predict/eta","outcome":"success","prediction":{"eta_minutes":31.680459532890467},"confidence":null,"confidence_type":"none","latency_ms":7.017500000074506,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:56.300Z","model_version":"eta_pipeline-cb2dd05222c6","endpoint":"/predict/eta","outcome":"success","prediction":{"eta_minutes":57.59714553719128},"confidence":null,"confidence_type":"none","latency_ms":6.831000000147469,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:57.099Z","model_version":"cancel_pipeline-ba60682f4897","endpoint":"/predict/cancel-risk","outcome":"success","prediction":{"cancel_flag":0},"confidence":0.03373938329584778,"confidence_type":"uncalibrated_probability","latency_ms":8.710699999937788,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:57.107Z","model_version":"cancel_pipeline-ba60682f4897","endpoint":"/predict/cancel-risk","outcome":"success","prediction":{"cancel_flag":1},"confidence":0.1944396430145663,"confidence_type":"uncalibrated_probability","latency_ms":7.293099999969854,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:57.115Z","model_version":"cancel_pipeline-ba60682f4897","endpoint":"/predict/cancel-risk","outcome":"success","prediction":{"cancel_flag":0},"confidence":0.016121064239146905,"confidence_type":"uncalibrated_probability","latency_ms":6.9901000001664215,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:57.115Z","model_version":"cancel_pipeline-ba60682f4897","endpoint":"/predict/cancel-risk","outcome":"success","prediction":{"cancel_flag":0},"confidence":0.009863597608289055,"confidence_type":"uncalibrated_probability","latency_ms":6.616499999836378,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:57.133Z","model_version":"cancel_pipeline-ba60682f4897","endpoint":"/predict/cancel-risk","outcome":"success","prediction":{"cancel_flag":0},"confidence":0.012364957201578871,"confidence_type":"uncalibrated_probability","latency_ms":8.695500000158063,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:57.143Z","model_version":"cancel_pipeline-ba60682f4897","endpoint":"/predict/cancel-risk","outcome":"success","prediction":{"cancel_flag":1},"confidence":0.3094672928303035,"confidence_type":"uncalibrated_probability","latency_ms":8.31400000015492,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:57.151Z","model_version":"cancel_pipeline-ba60682f4897","endpoint":"/predict/cancel-risk","outcome":"success","prediction":{"cancel_flag":0},"confidence":0.01607178622814494,"confidence_type":"uncalibrated_probability","latency_ms":7.467800000085845,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:57.158Z","model_version":"cancel_pipeline-ba60682f4897","endpoint":"/predict/cancel-risk","outcome":"success","prediction":{"cancel_flag":0},"confidence":0.05331143555637903,"confidence_type":"uncalibrated_probability","latency_ms":7.480699999632634,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:57.169Z","model_version":"cancel_pipeline-ba60682f4897","endpoint":"/predict/cancel-risk","outcome":"success","prediction":{"cancel_flag":0},"confidence":0.02738030427844694,"confidence_type":"uncalibrated_probability","latency_ms":6.784600000173668,"status_code":200,"error_category":null}
{"timestamp":"2026-12-17T07:55:57.178Z","model_version":"cancel_pipeline-ba60682f4897","endpoint":"/predict/cancel-risk","outcome":"success","prediction":{"cancel_flag":0},"confidence":0.07128250386734589,"confidence_type":"uncalibrated_probability","latency_ms":8.570699999836506,"status_code":200,"error_category":null}
```

### Post-Task 4 integrity

- Frozen SHA-256 hashes re-verified MATCH (same 8 artifacts as before); README SHA-256 unchanged `c1c34c4eacc6ab9e80bf81b8e4a8bcae6dc908d9d56193b067a3624fd40d742b`.
- `logs/predictions.jsonl` remains git-ignored; temporary benchmark log was used and no local prediction log was left behind by this verification.
- No Docker rebuild/run performed; existing Task 2 image is stale relative to this new `mlops` import and must be rebuilt during final integration verification.
## Part E Task 5 - Drift detection (actual)

- Date (IST): 2026-12-17
- Scope: Task 5 only (`mlops/drift.py`, `tests/test_drift.py`, report/log evidence). No new dependencies, no model loading/inference, no retraining, no API changes, no Docker rebuild, no README changes, no Task 6 work.

### Drift CLI execution

Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m mlops.drift
```
Process exit status: `0`.

Actual output (tables + checks):
```text
## Drift table A: train vs original test
| feature         | type        | model_feature_status          |   reference_count |   current_count |   bin_or_category_count |   ks_statistic |   ks_pvalue |      psi | status   |
|:----------------|:------------|:------------------------------|------------------:|----------------:|------------------------:|---------------:|------------:|---------:|:---------|
| items           | numeric     | model_feature                 |              9568 |            2392 |                       6 |       0.008048 |    0.99962  | 0.000743 | no_drift |
| order_value_inr | numeric     | model_feature                 |              9568 |            2392 |                      10 |       0.013273 |    0.886114 | 0.001673 | no_drift |
| distance_km     | numeric     | model_feature                 |              9180 |            2301 |                      10 |       0.014177 |    0.847073 | 0.003079 | no_drift |
| prep_time_min   | numeric     | model_feature_with_assumption |              9282 |            2318 |                      10 |       0.014361 |    0.832381 | 0.002965 | no_drift |
| rider_load      | numeric     | model_feature_with_assumption |              9287 |            2314 |                       5 |       0.004769 |    1        | 0.000898 | no_drift |
| promo_used      | numeric     | model_feature                 |              9568 |            2392 |                       1 |       0.008048 |    0.99962  | 0        | no_drift |
| weather         | categorical | model_feature_categorical     |              9568 |            2392 |                       4 |     nan        |  nan        | 0.000681 | no_drift |

## Drift table B: train vs shifted test
| feature         | type        | model_feature_status          |   reference_count |   current_count |   bin_or_category_count |   ks_statistic |   ks_pvalue |      psi | status            |
|:----------------|:------------|:------------------------------|------------------:|----------------:|------------------------:|---------------:|------------:|---------:|:------------------|
| items           | numeric     | model_feature                 |              9568 |            2392 |                       6 |       0.008048 |    0.99962  | 0.000743 | no_drift          |
| order_value_inr | numeric     | model_feature                 |              9568 |            2392 |                      10 |       0.013273 |    0.886114 | 0.001673 | no_drift          |
| distance_km     | numeric     | model_feature                 |              9180 |            2301 |                      10 |       0.617845 |    0        | 4.89395  | significant_drift |
| prep_time_min   | numeric     | model_feature_with_assumption |              9282 |            2318 |                      10 |       0.014361 |    0.832381 | 0.002965 | no_drift          |
| rider_load      | numeric     | model_feature_with_assumption |              9287 |            2314 |                       5 |       0.004769 |    1        | 0.000898 | no_drift          |
| promo_used      | numeric     | model_feature                 |              9568 |            2392 |                       1 |       0.008048 |    0.99962  | 0        | no_drift          |
| weather         | categorical | model_feature_categorical     |              9568 |            2392 |                       4 |     nan        |  nan        | 0.232037 | significant_drift |

## Shift metadata
{
  "changed_weather_rows": 414,
  "distance_km_missing_preserved": 91,
  "distance_km_non_missing_shifted": 2301,
  "original_heavy_rain_count": 184,
  "other_columns_unchanged": true,
  "rows_relabelled_to_heavy_rain": 414,
  "seed": 42,
  "selected_indices_preview": [
    12,
    14,
    21,
    31,
    40,
    45,
    46,
    48,
    62,
    74
  ],
  "selected_unique_indices_count": 414,
  "target_heavy_rain_count": 598,
  "total_rows": 2392
}

## Weather counts
{
  "test_original": {
    "clear": 1670,
    "heavy_rain": 184,
    "missing": 46,
    "rain": 492
  },
  "test_shifted": {
    "clear": 1349,
    "heavy_rain": 598,
    "missing": 37,
    "rain": 408
  },
  "train_reference": {
    "clear": 6566,
    "heavy_rain": 756,
    "missing": 193,
    "rain": 2053
  }
}

## Acceptance checks
{
  "original_all_psi_le_0_20": true,
  "original_features_over_0_20": [],
  "shifted_distance_km_psi": 4.893950590380658,
  "shifted_distance_km_psi_gt_0_20": true
}
```

### Focused tests

Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe tests\test_drift.py
```
Actual output (exit `0`):
```text
PASS test_identical_numeric_distribution_zero_psi
PASS test_known_numeric_shift_has_positive_psi_and_ks
PASS test_duplicate_quantile_edges_collapse
PASS test_promo_used_single_bin_zero_by_definition
PASS test_empty_bin_smoothing_is_finite
PASS test_out_of_reference_range_values_counted
PASS test_missing_numeric_values_ignored_independently
PASS test_weather_psi_four_categories_including_missing
PASS test_drift_classification_boundaries
PASS test_shifted_copy_exact_distance_and_weather_rules
PASS test_shifted_copy_deterministic_and_only_target_columns_change
PASS test_real_dataset_reference_counts_and_original_acceptance

All 12 Part E Task 5 drift checks passed.
```

### Post-Task 5 integrity

- Frozen SHA-256 hashes re-verified MATCH (all 8 artifacts) after Task 5.
- README unchanged (`c1c34c4eacc6ab9e80bf81b8e4a8bcae6dc908d9d56193b067a3624fd40d742b`).
- Original `data/train.csv` and `data/test.csv` were not overwritten; shifted dataset existed only in memory.
## Part E Task 5 - PSI smoothing correction (actual)

- Date (IST): 2026-12-17
- Scope: corrected Task 5 PSI smoothing only; no new deps, no model loading, no retraining, no API changes, no Docker rebuild, no Task 6.

### Code/test correction
- `mlops/drift.py`: epsilon (`1e-4`, assignment) now applied only to zero-proportion bins/categories; nonzero bins unchanged; vector renormalized to sum to 1. Same convention used by numeric and weather PSI. Quantile edges, actual bin counts, single-bin promo behavior, KS calculation, seed, shifted-copy construction, and thresholds unchanged.
- `tests/test_drift.py`: added `test_no_empty_bins_not_altered_by_smoothing` (asserts no change when no empty bins; PSI equals unsmoothed manual value). Total 13 tests.

### Rerun commands (actual)

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe tests\test_drift.py
```
Exit: `0`. Output: 13 PASS including `PASS test_no_empty_bins_not_altered_by_smoothing`; `All 13 Part E Task 5 drift checks passed.`

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m mlops.drift
```
Exit: `0`.

### Corrected drift table A (train vs original test)
| feature | ref | cur | bins/cats | KS | KS p | PSI | status |
|---|---:|---:|---:|---:|---:|---:|---|
| items | 9568 | 2392 | 6 | 0.008048 | 0.99962 | 0.000744 | no_drift |
| order_value_inr | 9568 | 2392 | 10 | 0.013273 | 0.886114 | 0.001676 | no_drift |
| distance_km | 9180 | 2301 | 10 | 0.014177 | 0.847073 | 0.003085 | no_drift |
| prep_time_min | 9282 | 2318 | 10 | 0.014361 | 0.832381 | 0.002971 | no_drift |
| rider_load | 9287 | 2314 | 5 | 0.004769 | 1.0 | 0.000899 | no_drift |
| promo_used | 9568 | 2392 | 1 | 0.008048 | 0.99962 | 0.0 | no_drift |
| weather | 9568 | 2392 | 4 | n/a | n/a | 0.000682 | no_drift |

### Corrected drift table B (train vs shifted test)
| feature | ref | cur | bins/cats | KS | KS p | PSI | status |
|---|---:|---:|---:|---:|---:|---:|---|
| items | 9568 | 2392 | 6 | 0.008048 | 0.99962 | 0.000744 | no_drift |
| order_value_inr | 9568 | 2392 | 10 | 0.013273 | 0.886114 | 0.001676 | no_drift |
| distance_km | 9180 | 2301 | 10 | 0.617845 | 0.0 (numerical underflow / rounded zero) | 4.893891 | significant_drift |
| prep_time_min | 9282 | 2318 | 10 | 0.014361 | 0.832381 | 0.002971 | no_drift |
| rider_load | 9287 | 2314 | 5 | 0.004769 | 1.0 | 0.000899 | no_drift |
| promo_used | 9568 | 2392 | 1 | 0.008048 | 0.99962 | 0.0 | no_drift |
| weather | 9568 | 2392 | 4 | n/a | n/a | 0.232294 | significant_drift |

### Acceptance/notes
- Original all PSI <= 0.20: PASS (max 0.003085). Shifted `distance_km` PSI > 0.20: PASS (4.893891). Weather shifted PSI 0.232294 (significant; observed).
- Shift metadata/counts unchanged: +4 km on 2301 non-missing distance_km rows, 91 missing preserved; heavy_rain 184->598 by relabeling 414 rows, seed 42, selected unique; weather counts train `6566/2053/756/193`, test original `1670/492/184/46`, shifted `1349/408/598/37`.
- Extremely small KS p-value for shifted distance_km reported as numerical underflow / rounded zero (not exact mathematical zero).

### Post-correction integrity
- Frozen SHA-256 hashes re-verified MATCH after correction (all 8 artifacts). README unchanged.
- No retraining, no model loading, no dataset overwrite, no Task 6 work.
## Part E Task 6 - Responsible AI (actual)

- Date (IST): 2026-12-17
- Scope: Task 6 only. No retraining, no new dependencies, no API/RAG/threshold changes, no Docker rebuild, no README edits, no Task 7.

### Files (Task 6)
- New: mlops/fairness.py, `tests/test_fairness.py`, docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md
- Updated (append-only evidence): `reports/partE_serving_and_responsible_ai.md`, docs/verification_log.md
### Fairness CLI execution

Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m mlops.fairness
```
Exit: 0

Actual output:
```text
## Fairness by city (test set, threshold=0.09)
| city | n_orders | actual_cancellations | TN | FP | FN | TP | selection_rate | TPR | FPR | precision |
|---|---|---|---|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 394 | 91 | 13 | 20 | 0.214286 | 0.606061 | 0.187629 | 0.180180 |
| Delhi | 450 | 25 | 362 | 63 | 11 | 14 | 0.171111 | 0.560000 | 0.148235 | 0.181818 |
| Hyderabad | 426 | 29 | 336 | 61 | 9 | 20 | 0.190141 | 0.689655 | 0.153652 | 0.246914 |
| Mumbai | 525 | 29 | 382 | 114 | 9 | 20 | 0.255238 | 0.689655 | 0.229839 | 0.149254 |
| Pune | 473 | 41 | 368 | 64 | 18 | 23 | 0.183932 | 0.560976 | 0.148148 | 0.264368 |

## Fairness summary
{
  "demographic_parity_difference": 0.08412698412698416,
  "demographic_parity_max_city": "Mumbai",
  "demographic_parity_min_city": "Delhi",
  "equal_opportunity_difference": 0.1296551724137931,
  "equal_opportunity_max_tpr_city": "Hyderabad",
  "equal_opportunity_min_tpr_city": "Delhi",
  "max_selection_rate": 0.25523809523809526,
  "max_tpr": 0.6896551724137931,
  "min_selection_rate": 0.1711111111111111,
  "min_tpr": 0.56,
  "selection_ratio": 0.6703980099502487,
  "selection_ratio_below_0_80": true,
  "selection_ratio_threshold": 0.8
}

## Human oversight risk bands (test-set reporting only)
| band | probability_interval | order_count | expected_orders_per_1000 | actual_cancellations | observed_cancellation_rate | proposed_intervention | estimated_cost_implication |
|---|---|---|---|---|---|---|---|
| low | [0.00, 0.09) | 1902 | 795.151 | 60 | 0.031546 | No proactive intervention; standard order tracking. | No additional outreach cost. |
| medium | [0.09, 0.20) | 329 | 137.542 | 38 | 0.115502 | Proactive confirmation message (automated/app/SMS) asking customer to confirm intent; no auto-cancel. | Low-cost automated message; no rider dispatch decision automated. |
| high | [0.20, 1.00] | 161 | 67.308 | 59 | 0.366460 | Human support call / manual review before dispatch escalation; offer assistance, do not auto-cancel. | Higher human-review/contact cost; reserved for highest-risk cases. |

## Band totals
{
  "band_total": 2392,
  "lower_threshold": 0.09,
  "per_1000_total": 1000.001,
  "upper_threshold": 0.2
}
```

### Focused tests

Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe tests\test_fairness.py
```
Exit: 0
Output:
```text
PASS test_confusion_counts_basic
PASS test_fairness_metric_calculations
PASS test_undefined_denominators_return_none
PASS test_selection_ratio_threshold_flag
PASS test_risk_band_boundaries_and_exhaustive
PASS test_per_1000_volume_and_band_totals
PASS test_real_test_aggregate_and_cities

All 7 Part E Task 6 fairness/oversight checks passed.
```

### Task 6 checks (actual)
- Aggregate confusion reproduced: TN=1842, FP=393, FN=60, TP=97.
- All 5 canonical cities reported; city counts sum to 2392.
- Selection ratio 0.670398 < 0.80 (flag true). Demographic parity diff 0.084127. Equal opportunity diff 0.129655.
- Undefined denominators handled explicitly (safe_div -> None; rendered undefined (denominator=0)); none occurred.
- Risk bands exhaustive/non-overlapping with fixed boundaries from training-only OOF evidence (lower 0.09 frozen, upper 0.20 justified by OOF precision/volume/cost trade-off; no test optimization). Band counts sum 2392; per-1000 sum 1000.001.
- Privacy table covers 38 fields across 8 source files (orders 16, restaurants 5, customers 6, anomaly_truth 1, interactions 3, tickets 3, help_center 2, golden_set 2). Logging verified allow-list/no raw IDs/questions/bodies.
- Model cards and ADR/risk register created from verified evidence.

### Post-Task 6 integrity
- Frozen SHA-256 hashes re-verified MATCH after Task 6 (8 artifacts including README).
- README unchanged. No model retrain, no threshold/API/RAG changes, no Docker rebuild.

## Final audit sequence F1-F3 (actual)

### F1 - Repository audit
- No confirmed missing mandatory deliverables: required code, data, reports, prompts, experiments, MLOps modules, model artifacts, docs, Dockerfile, and ignore files were located at their documented paths.
- Documentation discrepancies were corrected during the audit; corrected README/data-dictionary statements were retained and no historical Task 1-6 evidence was removed.
- Prompt hash discrepancies were explained by line-ending representation, not content drift: git-blob/LF and Windows working-tree/CRLF hashes differ for the same prompt text. Examples recorded in `reports/partD_support_assistant.md` include `prompts/security_classifier.txt` LF `1cd2eb420c7501f8cf6b951afc8cefe9a55b0c5145ee1301ffc514ca04646dfd` vs CRLF `006595d4e300b9fd692063edbb48dc0014b8ec509334c51e93cfd6f533988486`; `prompts/security_classifier_fewshot.txt` LF `4d0c08d30cba9078bb2ea778967dedca973a44c02fdc7794a31ecdeeea54642f` vs CRLF `2bf018b42b68b26eb0f087e328e3aa8bd7692de862a57a5bd2cffe03803625ca`; and `prompts/judge_rubric.txt` LF `b4e701b3533498a7898cd1979f95cd4255f6122ff07deff80802a89db3a33bc8` vs CRLF `a5cd458dcd8453cdd018cfadc16f423fce4e9a8ea04305c66837b58ec3c0dab7`.
- KNN Task 3 evidence preserved: selected `K=11` with lowest mean cross-validated RMSE `7.054709` minutes.
- Frozen artifacts and genuine human ratings were preserved. Human review SHA-256 remained `01107b489fd82ebd5fea6146f9b4bfd78d282e034c09a88c63f8c26d1d263ac7`; no generation of replacement human ratings was attempted.

### F1.1 - Regression environment and initial selected regression
- Host interpreter: Python `3.12.10`.
- Host dependency check: `.\.venv\Scripts\python.exe -m pip check` → `No broken requirements found.`, exit `0`.
- `pytest` was unavailable, so a reproducible direct Python runner was used. Actual runner invocation (final successful form after the F2.1 assertion correction):

```powershell
$env:PYTHONPATH="."; $env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; .\.venv\Scripts\python.exe -c "import importlib.util, traceback
mods=[
('tests/test_report_section_preservation.py','tests/test_report_section_preservation.py'),
('tests/test_features.py','tests/test_features.py'),
('tests/test_guardrails.py','tests/test_guardrails.py'),
('tests/test_assistant_evaluation.py','tests/test_assistant_evaluation.py'),
('tests/test_monitoring.py','tests/test_monitoring.py'),
('tests/test_drift.py','tests/test_drift.py'),
('tests/test_fairness.py','tests/test_fairness.py'),
('tests/test_pipeline_gates.py','tests/test_pipeline_gates.py'),
('tests/test_eta_saved_model.py','tests/test_eta_saved_model.py'),
('tests/test_cancel_saved_model.py','tests/test_cancel_saved_model.py'),
('tests/test_rag_grounding_refinement.py','tests/test_rag_grounding_refinement.py')]
failed=[]
passed=0
for i,(path,_) in enumerate(mods):
 spec=importlib.util.spec_from_file_location('f2_mod_'+str(i),path)
 m=importlib.util.module_from_spec(spec)
 try:
  spec.loader.exec_module(m)
  tests=[getattr(m,n) for n in dir(m) if n.startswith('test_') and callable(getattr(m,n))]
  if hasattr(m,'main') and callable(m.main):
   m.main(); count=len(tests) or 1; print('PASS_MODULE',path,'tests',count)
  elif tests:
   for t in tests: t(); print('PASS',t.__name__)
   count=len(tests); print('PASS_MODULE',path,'tests',count)
  else: raise AssertionError('no executable tests found')
  passed+=count
 except Exception as e:
  failed.append((path,type(e).__name__,str(e)))
  print('FAIL_MODULE',path,type(e).__name__,str(e))
  traceback.print_exc()
print('TOTAL_EXECUTED',passed)
print('FAILED_MODULES',len(failed))
raise SystemExit(1 if failed else 0)"; "EXIT_CODE=$LASTEXITCODE"
```
- Initial selected regression result: `82/83`. The only failing assertion was a stale report-format expectation in `tests/test_assistant_evaluation.py`, not an application failure.
- Expensive experiments were intentionally not repeated; verification used frozen artifacts and selected local checks only.

### F2 - Runtime integration
- Data integrity: train `9568`, test `2392`, overlap `0`; all `120` injected abnormal-basket anomalies were retained for Part C ground-truth evaluation.
- Normal release gates: `overall=PASS`, exit `0`. Deliberate release-gate failure: `overall=FAIL`, exit `1`, expected; it mutated only an in-memory copy.
- Predictive evidence: ETA RMSE improvement `66.682402%` (`66.6824022098606` full precision); cancellation average precision `0.32952520471965807`.
- Five-row API/offline parity: ETA and cancellation absolute differences both `0.0`; six API endpoints verified locally.
- Real local support checks passed: benign refund-timeline answer, prompt-injection refusal, and out-of-scope similarity refusal.
- Corrected drift evidence: original maximum PSI `0.003085`; shifted `distance_km` PSI `4.89389127134574`; shifted `weather` PSI `0.232294`.
- Responsible-AI evidence: fairness selection ratio `0.6703980099502487`; human oversight bands `1902/329/161` (low/medium/high, total `2392`).

### F2.1 - Stale assertion correction and final regression
- Corrected only `tests/test_assistant_evaluation.py` line 282 to match the approved report-format wording. Old expectation: `assert 'selected unrelated policy \`ZPOL-RP-09\` instead of \`ZPOL-RF-01\`' in report`. Corrected expectation: `assert 'selecting an unrelated policy (\`ZPOL-RP-09\` instead of \`ZPOL-RF-01\`)' in report`. No application logic, dependency, model, threshold, or generated dataset was changed.
- Focused direct invocation: `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe tests\test_assistant_evaluation.py` → `assistant evaluation tests passed`, `8/8`, exit `0`.
- Final selected regression result: `TOTAL_EXECUTED 83`, `FAILED_MODULES 0`, `EXIT_CODE=0` across 11 selected modules: report-section preservation (2), features (9), guardrails (8), assistant evaluation (8), monitoring (9), drift (13), fairness (7), pipeline gates (14), ETA saved model (7), cancellation saved model (5), and RAG grounding refinement (1).

### F3 - Final Docker evidence
- Build command: `docker build -t zomato-order-intelligence:local .`
- Build exit `0`; duration `4.84` seconds. Existing Dockerfile and build cache were reused; no `--no-cache`, `--pull`, or prune. No build warnings or errors were observed.
- Image ID: `sha256:98fa9ba26307837ed623fc5417bb54e963a45f6dd7d64683e1d21e44c00e4b03`; size `3,203,485,167` bytes.
- Run command: `docker run --rm -d --name zomato-capstone -p 127.0.0.1:8000:8000 zomato-order-intelligence:local`
- Container ID: `aa5b0c0165176535155b50d719cec8d03f43be26ad6ec4722bcf2baa78dfddfa`; startup succeeded; health check succeeded on bounded attempt 3 with HTTP `200 {"status":"ok"}`.
- `GET /` and `GET /info` returned HTTP `200`. `POST /predict/eta` and `POST /predict/cancel-risk` returned HTTP `200`; invalid `items=0` returned HTTP `422`.
- Frozen order `100005`: ETA `56.606254005439375`; cancellation probability `0.054064466631260744`; flag `0`; threshold `0.09`; offline differences both `0.0`. `/info` versions matched ETA `eta_pipeline-cb2dd05222c6` and cancel `cancel_pipeline-ba60682f4897`.
- Three actual safe JSON records verified in `/app/logs/predictions.jsonl` (successful ETA, successful cancellation prediction, invalid-request validation error):

```json
{"confidence":null,"confidence_type":"none","endpoint":"/predict/eta","error_category":null,"latency_ms":139.6001130000002,"model_version":"eta_pipeline-cb2dd05222c6","outcome":"success","prediction":{"eta_minutes":56.606254005439375},"status_code":200,"timestamp":"2026-12-18T12:21:49.071Z"}
{"confidence":0.054064466631260744,"confidence_type":"uncalibrated_probability","endpoint":"/predict/cancel-risk","error_category":null,"latency_ms":10.35037399998373,"model_version":"cancel_pipeline-ba60682f4897","outcome":"success","prediction":{"cancel_flag":0},"status_code":200,"timestamp":"2026-12-18T12:21:49.085Z"}
{"confidence":null,"confidence_type":"none","endpoint":"/predict/eta","error_category":"validation_error","latency_ms":0.6616450000080931,"model_version":"eta_pipeline-cb2dd05222c6","outcome":"validation_error","prediction":null,"status_code":422,"timestamp":"2026-12-18T12:21:49.110Z"}
```

- Container environment: Python `3.12.16`; PyTorch `2.15.0+cpu`; `torch.version.cuda=None`; `torch.cuda.is_available()=False`; `pip check` exit `0`; `mlops.monitoring`, `mlops.drift`, `mlops.fairness`, and `mlops.pipeline_gates` imported successfully.
- `/support/ask` was **not** executed inside Docker. Real local support inference passed F2. No container model downloads and no Chroma rebuild occurred; `/app/chroma_store` and the HF cache were absent.
- Container logs were captured, then `docker stop zomato-capstone` exit `0`; the container was removed by `--rm`, no port 8000 listener remained (only client-side TIME_WAIT entries), and the image was retained. Frozen artifacts, prompts, experiments, reports, and Git status were unchanged by F3.

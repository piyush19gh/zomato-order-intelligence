# Part E - Serving, MLOps, monitoring and responsible AI

## Task 1 - API

### Scope
- Technical Tasks 1-6 are implemented and evidenced in this workspace: API, packaging artifacts, release gates, structured logging/monitoring, drift detection, and responsible-AI documentation/artifacts.
- The final Docker rebuild and integration verification after the latest `mlops` imports were completed successfully in F3 and are recorded below. No retraining or threshold tuning was performed, and final commit/push remain pending; this report does not claim repository submission.

### API surface (`app/main.py`)
- `GET /` -> welcome message.
- `GET /health` -> exact `{"status":"ok"}`.
- `GET /info` -> actual model names/versions/paths/types, cancel+RAG thresholds, raw input fields and engineered feature lists.
- `POST /predict/eta` -> validates input, builds one-row DataFrame, calls frozen ETA pipeline, returns `eta_minutes` and `model_version`.
- `POST /predict/cancel-risk` -> validates input, uses `predict_proba(... )[:,1]` (no default classifier label prediction), reads frozen threshold from `models/cancel_threshold.json` (`0.09`), returns `cancel_probability`, `flag` (binary integer `0|1`, `1` when `probability >= 0.09`), `threshold`, `model_version`.
- `POST /support/ask` -> validates request, reuses `app.support_service.guarded_answer(...)`, returns `answer`, `refused`, `sources`, `guardrail_decisions`; preserves approved guardrail order/configuration and RAG evidence-constrained behavior.

### Startup/model loading
- FastAPI lifespan loads predictive artefacts once per app instance:
  - `models/eta_pipeline.joblib`
  - `models/cancel_pipeline.joblib`
  - `models/cancel_threshold.json` (frozen threshold)
  - `models/rag_threshold.json` read for info (default 0.25 only if missing)
- Startup verifies both pipelines begin with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`.
- Stable reproducible model versions are derived from saved artefact SHA-256 prefixes:
  - ETA: `eta_pipeline-cb2dd05222c6`
  - Cancel: `cancel_pipeline-ba60682f4897`
- No model reload per request; `tests/api_checks.py` asserts pipeline object identity remains unchanged across requests.

### Schemas / validation (`app/schemas.py`)
- Raw prediction request schema derived from `src.features.build_features` inputs:
  - `order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used, restaurant_id`
- Validation rules:
  - `extra="forbid"` (reject unknown/target/leakage fields including `delivery_time_min`, `cancelled`, `refund_issued`, `is_value_outlier`)
  - `items >= 1` (and upper bound), `promo_used` in {0,1}
  - `weather` restricted to `clear|rain|heavy_rain`; missing/invalid weather -> 422
  - valid datetime (`order_ts` parseable; year sanity bound)
  - finite numeric ranges for value/distance/prep/rider load
  - supported categoricals constrained by Literal types (`city`, `payment_mode`, `weather`)
  - `restaurant_id` required; restaurant metadata availability is enforced by the existing frozen pipeline/build_features join path (invalid IDs do not get synthetic feature engineering)
- `prep_time_min` and `rider_load` remain nullable to preserve existing pipeline imputation behavior; weather is not silently defaulted.
- Support request requires non-empty `question` (trimmed), max length 1000.

### Feature parity / training-serving skew control
- API converts validated payload into a single-row raw DataFrame with exact raw fields and calls frozen pipelines directly.
- No request-time recomputation of restaurant frequency counts.
- No duplicated feature engineering outside the saved pipelines.
- `src.features` is importable as both `src.features` and `features` for frozen joblib compatibility.

### Support endpoint integration / safety
- `/support/ask` delegates to `app.support_service.guarded_answer()` (approved Part D Task 5 integration).
- Preserves: harmful-content routing, two-level injection guard, corrected few-shot security classifier (64-token max in guard), OR rule/fail-closed behavior, hybrid/cross-encoder retrieval, dense threshold 0.25, evidence-constrained selection, output sanitization.
- Blocked requests do not reach retrieval/generation (enforced by service and smoke-checked by API test).
- Unavailable support resources return exact refusal string `"I don't have information about that. Please contact support."` with `refused=true` and guardrail decision metadata indicating unavailability; predictive endpoints remain functional.
- Raw prompts/internal exceptions/sensitive diagnostics are not exposed by the API response.

### Mandatory checks executed (actual)
Portable command (run from repository root):
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe tests\api_checks.py
```
Portability note: the previous command used an absolute repo path and also included `src/` in `PYTHONPATH`; this was unnecessary. `tests/api_checks.py` and `app/main.py` add the repo root/src to `sys.path` and map `features` -> `src.features` for frozen joblib deserialization, so the portable repo-root command with `PYTHONPATH=.` works without retraining/reserializing pipelines.

Result: PASS (exit code 0). Evidence captured in `docs/verification_log.md`.

Observed checks:
- all 6 endpoints returned 200 on valid input
- invalid `items=0` -> 422; invalid weather -> 422; missing weather -> 422
- both pipelines start with `build_features`
- startup loaded predictive artefacts once (object identity unchanged across requests)
- 5 deterministic `data/test.csv` rows (no missing required model inputs) matched offline ETA and cancel probabilities with abs diff `0.0` (<= 1e-9)
- cancellation flags correct (`flag` binary `0|1`, equals `probability >= 0.09`)
- real support smokes passed: benign refund timeline (authoritative 5-7 working days answer), prompt injection refused with blocked guard decision and RAG skipped, OOS refused by similarity guard (`threshold_decision=refuse`, `refused_reason=threshold`)

Five-row parity summary (from actual portable run):
| row | order_id | offline_eta | api_eta | eta_abs_diff | offline_cancel_prob | api_cancel_prob | cancel_abs_diff | threshold | api_flag |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100005 | 56.606254005439375 | 56.606254005439375 | 0.0 | 0.054064466631260744 | 0.054064466631260744 | 0.0 | 0.09 | 0 |
| 2 | 100006 | 52.805447340961955 | 52.805447340961955 | 0.0 | 0.008706604619398347 | 0.008706604619398347 | 0.0 | 0.09 | 0 |
| 3 | 100008 | 52.30342162049639 | 52.30342162049639 | 0.0 | 0.10635255105893639 | 0.10635255105893639 | 0.0 | 0.09 | 1 |
| 4 | 100014 | 54.38527151409665 | 54.38527151409665 | 0.0 | 0.013929562889431119 | 0.013929562889431119 | 0.0 | 0.09 | 0 |
| 5 | 100017 | 58.84201849117678 | 58.84201849117678 | 0.0 | 0.020040304337274842 | 0.020040304337274842 | 0.0 | 0.09 | 0 |

Max abs diff: ETA `0.0`, cancel probability `0.0`.

### Uvicorn run command (local)
```powershell
$env:PYTHONPATH="E:\zomato-order-intelligence;E:\zomato-order-intelligence\src"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Limitations / notes
- Support endpoint depends on local model/index resources; first run may load/download HF models (observed during real smoke check). Unavailable support resources return the exact refusal string and do not block predictive endpoints.
- At the Task 1 checkpoint, the API used in-process model objects (single app instance) and simple synchronous handlers; request logging/monitoring had not yet been added. Task 4 later added and verified it.
- No authentication/rate limiting/production hardening beyond assignment Task 1 scope.

## Task 2 - Packaging and Docker

### Dependency / ignore-file verification
- `requirements.txt` remains pinned to tested versions already used in `.venv` (no upgrades/reinstalls/downgrades; no `pip freeze`). FastAPI serving pins retained: `fastapi==0.115.6`, `starlette==0.41.3`, `uvicorn==0.56.0`, `pydantic==2.14.4`, `httpx==0.29.0`.
- PyTorch CPU-only requirement preserved: `torch==2.15.0+cpu` with official CPU wheel index (`https://download.pytorch.org/whl/cpu`).
- `.venv` check: `python -m pip check` => `No broken requirements found.`; `torch` reports `2.15.0+cpu`, CUDA `None`.
- `.gitignore` updated minimally to also exclude `.env`/`.env.*` and secret key files (`*.pem`, `*.key`) while preserving existing ignores for `assignment_reference.pdf`, `__pycache__`, `.venv`, `chroma_store/`, `logs/predictions.jsonl`, etc.
- `.dockerignore` updated minimally to exclude `.git` and env/secret files; keeps required runtime code/data/models/prompts included (does not exclude `models/`, `data/restaurants.csv`, `data/help_center.json`, `prompts/`, `app/`, `src/`, `guardrails/`).

### Dockerfile (assignment Task 2)
- Created `Dockerfile` with: `FROM python:3.12-slim`, `WORKDIR /app`, copy `requirements.txt` before code, CPU-only pip install (`--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple`, `--no-cache-dir`), copy required runtime files, `PYTHONPATH=/app:/app/src`, `EXPOSE 8000`, Uvicorn CMD on `0.0.0.0:8000` with `--workers 1`.
- No `libgomp1` installed (no observed container XGBoost import failure; not built).
- No pretrained LLM/embedding/reranker weights downloaded during image build.
- Container copy includes predictive/runtime artefacts needed for ETA/cancel endpoints and support fallback files; it does **not** copy `chroma_store/` or pretrained HF model caches.

### Docker availability / execution (actual)
Command checks:
```powershell
docker --version
docker info
```
Historical result at that time: Docker CLI was not available on this machine (`docker` not recognized). `docker info` could not run.

Historical assignment page 6 fallback (Docker unavailable at that time): Dockerfile retained and graded by reading; local Uvicorn run used for runtime verification. **At that earlier checkpoint an image build could not be executed and no container build/run/health verification was claimed.** This statement is retained only as historical packaging evidence; the later verified build is recorded below.

### Local fallback runtime verification (actual)
Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```
Health check:
```powershell
Invoke-WebRequest -Uri http://127.0.0.1:8002/health -UseBasicParsing
```
Actual response: HTTP `200`, body `{"status":"ok"}`.

### CPU-only install strategy / support-resource limitation
- CPU-only strategy: pinned `torch==2.15.0+cpu` in `requirements.txt` and Dockerfile installs with official PyTorch CPU index before/default PyPI as extra index; no CUDA packages.
- Support-resource limitation: `/support/ask` reuses existing `app.support_service` fallback; when required support resources (local LLM/index/model cache) are unavailable, it returns the exact refusal string `"I don't have information about that. Please contact support."` with `refused=true` and unavailable-resource guardrail metadata. Predictive endpoints (`/predict/eta`, `/predict/cancel-risk`) load local frozen joblib artefacts at startup and remain functional.

### Task 2 follow-up: actual Docker runtime verification (Docker now available)

Docker was subsequently installed and verified by the user (Docker Desktop 4.103.0 / Docker Engine 29.10.2, Linux `amd64` backend, WSL 3.0.5.0). The earlier fallback record above is retained as historical evidence; actual container verification is recorded below.

- Preflight: HEAD `a621bda`; existing uncommitted Task 1?2 work preserved; 15.7 GB RAM / ~294 GB free disk; host port 8000 free; `.venv` `pip check` => `No broken requirements found.`; `.venv` torch `2.15.0+cpu` with CUDA `None`.
- Build command (from repository root): `docker build -t zomato-order-intelligence:local .`
  - Result: SUCCESS, exit code `0` (no packaging correction required).
  - Image: `zomato-order-intelligence:local`, image ID `5eeb51cf6b0c`, size `3.2GB`.
  - Build used existing Dockerfile: Linux Python 3.12 base, pinned requirements with official CPU PyTorch wheel index, required runtime files only; no `chroma_store/`, HF model cache, or pretrained weights copied into the image.
- Run command: `docker run --rm -d --name zomato-capstone -p 127.0.0.1:8000:8000 zomato-order-intelligence:local`
  - Container ID `4b812c926721f27f1d433bbac469eca09c8d568635070fe35f15f1cb30df2a84`; host bind restricted to `127.0.0.1`; Uvicorn startup succeeded (`Application startup complete`, `Uvicorn running on http://0.0.0.0:8000`).
- Health check: `GET http://127.0.0.1:8000/health` => HTTP `200`, body `{"status":"ok"}`.
- `/info`: HTTP `200`; ETA `eta_pipeline` version `eta_pipeline-cb2dd05222c6` (Lasso); cancel-risk `cancel_pipeline` version `cancel_pipeline-ba60682f4897` (LogisticRegression); cancel threshold `0.09`; RAG threshold `0.25`.
- Prediction parity (payload from `data/test.csv` row `order_id=100005`, previously verified offline values):
  - ETA HTTP `200`: `56.606254005439375` (offline `56.606254005439375`, abs diff `0.0` <= 1e-9).
  - Cancel HTTP `200`: `{"cancel_probability":0.054064466631260744,"flag":0,"threshold":0.09,"model_version":"cancel_pipeline-ba60682f4897"}` (offline `0.054064466631260744`, abs diff `0.0` <= 1e-9).
- CPU-only runtime check inside container: Python `3.12.16`, `torch 2.15.0+cpu`, `torch.cuda.is_available() == False`, `torch.version.cuda == None`; `python -m pip check` => `No broken requirements found.` (exit `0`). The build log shows `xgboost==3.4.1` pulls its transitive `nvidia-nccl-cu13` package from PyPI, but PyTorch itself is the CPU-only wheel and CUDA is unavailable.
- Support-resource limitation: `/support/ask` was intentionally **not** called inside the container; no pretrained LLM/embedding/reranker weights were downloaded. With no `chroma_store/` or HF caches in the image, support resources are unavailable and the existing service fallback returns the exact refusal `"I don't have information about that. Please contact support."` with `refused=true`; predictive endpoints remain functional as verified above.
- Cleanup: `docker stop zomato-capstone` => exit `0`; only this task's container stopped/removed (`--rm`); image `zomato-order-intelligence:local` retained. No host/WSL/Windows settings, `.venv`, frozen dependencies, or models changed.
- Frozen artefacts re-verified MATCH after verification; `.venv` imports remain functional; `README.md` hash was `c1c34c4eacc6ab9e80bf81b8e4a8bcae6dc908d9d56193b067a3624fd40d742b` at that historical checkpoint.

### Final verified Docker rebuild (F3 actual; supersedes the stale pre-F3 image evidence above)

- Build command: `docker build -t zomato-order-intelligence:local .` → exit `0`, duration `4.84` seconds, no `--no-cache`, `--pull`, or prune. Existing Dockerfile and build cache were reused; no warnings/errors were observed.
- Final image: `zomato-order-intelligence:local`, ID `sha256:98fa9ba26307837ed623fc5417bb54e963a45f6dd7d64683e1d21e44c00e4b03`, size `3,203,485,167` bytes.
- Run command: `docker run --rm -d --name zomato-capstone -p 127.0.0.1:8000:8000 zomato-order-intelligence:local` → container `aa5b0c0165176535155b50d719cec8d03f43be26ad6ec4722bcf2baa78dfddfa`, exit `0`.
- Startup/health: Uvicorn startup complete; `GET /health` HTTP `200 {"status":"ok"}` on bounded attempt 3. `GET /` and `GET /info` HTTP 200; `/info` reported ETA `eta_pipeline-cb2dd05222c6`, cancel `cancel_pipeline-ba60682f4897`, cancel threshold `0.09`, RAG threshold `0.25`.
- Predictive validation: `POST /predict/eta` HTTP 200 with `eta_minutes=56.606254005439375`; `POST /predict/cancel-risk` HTTP 200 with probability `0.054064466631260744`, flag `0`, threshold `0.09`. Both offline differences were `0.0`. `POST /predict/eta` with `items=0` returned HTTP 422.
- Structured logging: three safe JSONL records were verified in `/app/logs/predictions.jsonl` (successful ETA, successful cancellation, invalid-request validation error), each with the exact allow-listed fields and finite nonnegative latency; no raw body, identifiers or sensitive strings.
- Container environment: Python `3.12.16`; `torch 2.15.0+cpu`; `torch.version.cuda=None`; `torch.cuda.is_available()=False`; `pip check` exit `0`; all four MLOps modules imported successfully. `/app/chroma_store` and the HF cache were absent; `/support/ask` was not executed in Docker and no container model downloads or Chroma rebuild occurred. Real local support inference passed in F2.
- Cleanup: logs captured; `docker stop zomato-capstone` exit `0`; container removed via `--rm`; no port 8000 listener remained; image retained. Frozen artifacts, prompts, experiments, reports, and Git status were unchanged by F3.

## Task 3 - Release gates and verification

### Scope
- Implemented Task 3 only: reusable release gates in `mlops/pipeline_gates.py`, focused tests in `tests/test_pipeline_gates.py`, and Task 3 verification evidence.
- No retraining, refitting, reserialization, threshold tuning, dependency changes, API contract changes, Docker rebuild, README changes, Task 4 implementation, or git commit/stage/push.

### Gate design (`mlops/pipeline_gates.py`)
- Data quality gate:
  - Loads CSV with `keep_default_na=False, na_values=[""]` consistently with Part A.
  - Checks required engineered feature contract (`20` features, explicit names), target column/binary values/missing values, class balance against configurable minority threshold (default `0.05`), and each frozen pipeline's transformed feature contract (`32` explicit names).
  - Transforms the training frame through each frozen feature/preprocessing chain and rejects missing, nonfinite, or constant output columns with named reasons.
- Model performance gate:
  - ETA RMSE must be at most `0.70` of the training-mean baseline (`53.91660744147157` minutes; baseline RMSE `14.749624085190185`).
  - Cancellation average precision must be at least `2.0` times test positive prevalence; probabilities must be finite and in `[0,1]`.
  - Uses frozen `predict_proba(...)[:, 1]`, never the classifier's default `predict()` decision.
- Output quality gate:
  - Rejects nonfinite/nonpositive ETA predictions unrelated to the target and nonfinite/out-of-range cancellation probabilities.
  - Derives binary cancellation flags with `probability >= saved_threshold` (`0.09`), checks binary labels and threshold agreement, and reports counts.
- Failure reasons are returned as structured `GateReason` objects with stable codes/details/measurements; CLI prints per-gate PASS/FAIL, measurements, reasons, overall result, and returns `0` only if all three gates pass.

Actual data/test evidence:
- Data quality PASS: 9,568 training rows; classes `0=8942`, `1=626`; minority share `0.06542642140468227`; 20 engineered/32 transformed features; 0 missing/nonfinite/constant outputs for both pipelines.
- Model performance PASS: ETA test RMSE `4.914220428261196`; baseline RMSE `14.749624085190185`; ratio `0.33317597790139414`; improvement `66.6824022098606%`. Cancel AP `0.32952520471965807` vs required `0.13127090301003344` (prevalence `0.06563545150501672`).
- Output quality PASS: 2,392 predictions; ETA min `18.905404211709076`, max `140.09104524413576`; cancel probabilities `0.00004743497926535337` to `0.8397304403151573`; 490 positive/1902 zero flags; 0 threshold mismatches.

Verification commands and actual results:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m mlops.pipeline_gates
```
- Result: all three gates PASS; `overall=PASS exit_status=0`; process exit status `0`.

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m mlops.pipeline_gates --demo-failure
```
- Result: in-memory training copy with `items=1`; data quality FAIL (exit status `1`) with `constant_feature_after_preprocessing` for `num__items` in both `eta_pipeline` and `cancel_pipeline`; model performance/output quality PASS; `overall=FAIL exit_status=1`. No files were modified by the demonstration.

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe tests\test_pipeline_gates.py
```
- Result: all 14 focused checks PASS (exit status `0`). `pytest` is not installed in the existing `.venv`, so the repository's plain-Python direct-execution test convention was used.

### Threshold rationale and limitations
- The data-quality gate's minority threshold may need relaxation for naturally rare event types because a fixed absolute prevalence floor can reject otherwise valid models trained on genuinely uncommon events.
- These gates evaluate frozen predictive artifacts rather than RAG behavior; passing predictive release gates does not establish RAG safety, fairness, or unrestricted production readiness. No monitoring/logging pipeline (Task 4) was added.

### Frozen/runtime integrity after Task 3
- All eight frozen model/threshold/dataset SHA-256 values re-verified MATCH; `README.md` hash remains `c1c34c4eacc6ab9e80bf81b8e4a8bcae6dc908d9d56193b067a3624fd40d742b`.
- Existing `.venv`: `pip check` => `No broken requirements found.` (exit `0`); imports succeed (`Python 3.12.10`, `numpy 2.5.5`, `pandas 3.1.2`, `scikit-learn 1.9.1`, `torch 2.15.0+cpu`, CUDA `False`, exit `0`).
- Last git status shows only expected Part E uncommitted files plus new `mlops/pipeline_gates.py` and `tests/test_pipeline_gates.py`; no staged changes.

## Task 4 - Structured logging and metrics

### Scope
- Implemented Task 4 only: `mlops/monitoring.py`, instrumentation in `app/main.py`, `scripts/partE_monitoring_eval.py`, and `tests/test_monitoring.py`.
- No dependency changes, model retraining, RAG tuning, Docker rebuild, README changes, Task 5 implementation, staging, committing, or pushing.

### Monitoring architecture (`mlops/monitoring.py`)
- `MonitoringManager` composes a thread-safe `MonitoringMetrics` store and a `PredictionLogger` JSONL writer (locks around counter/gauge/latency updates and file append).
- Counters:
  - `total_prediction_requests`: increments once per monitored request that reaches the FastAPI middleware for `/predict/eta`, `/predict/cancel-risk`, or `/support/ask`, including successful responses, validation failures, inference failures, unavailable-resource responses, and support errors.
  - `total_errors`: increments once for monitored requests whose safe outcome is an error class or whose HTTP status is >= 400. Ordinary support refusals are not errors.
- Gauge:
  - `cancel_rolling_gauge` tracks the last 100 successful `/predict/cancel-risk` responses only (`outcome=success`, HTTP 200), storing the actual binary `flag` returned by the API (`int(probability >= saved threshold)`, saved threshold `0.09`).
  - Uses `deque(maxlen=100)`; before 100 observations it uses available observations.
- Latency distribution:
  - Per-request elapsed time is measured in middleware with `time.perf_counter()` (server-side request handling only; app/model startup is outside this boundary).
  - Latencies (ms) are stored in a bounded deque (`maxlen=10000`) and P50/P95/P99 are computed with `numpy.percentile`. Empty state returns `null` percentiles safely.

### Structured logging (`app/main.py` integration)
- Exactly one JSONL record is written per monitored request by middleware (single instrumentation layer; endpoint handlers only attach safe outcome metadata to `request.state.monitor`).
- Default path: `logs/predictions.jsonl` (already git-ignored and Docker-ignored). Benchmark/tests isolate logs via temporary paths / `PREDICTION_LOG_PATH`.
- Explicit allow-list record fields only: `timestamp`, `model_version`, `endpoint`, `outcome`, `prediction`, `confidence`, `confidence_type`, `latency_ms`, `status_code`, `error_category`.
- Never logged: raw request bodies, customer question/answer text, IDs/personal identifiers, IP addresses, email/phone/payment details, auth headers/tokens/API keys, or raw exception text.
- Prediction/confidence semantics:
  - ETA success: `prediction={"eta_minutes": ...}`, `confidence=null`, `confidence_type="none"` (no validated confidence estimate).
  - Cancellation success: `prediction={"cancel_flag": 0|1}`, `confidence=<cancel_probability>` (uncalibrated, explicitly documented), `confidence_type="uncalibrated_probability"`.
  - Support: only safe categorical outcome (`answered`, `refused`, `service_unavailable`, or `error`); `prediction=null`, `confidence=null`; retrieval similarity is not represented as calibrated confidence.
  - Validation/inference errors: safe outcome + sanitized `error_category`, null prediction/confidence.

### Simulated request evaluation (actual)
Command:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe scripts\partE_monitoring_eval.py
```
Workload (actual): 200 valid prediction requests through a lifespan-aware FastAPI `TestClient` (sequential, no external HTTP server), deterministic `data/test.csv` eligible complete rows with seed `42`: 100 `/predict/eta` + 100 `/predict/cancel-risk`. Benchmark used an isolated temporary log/counter state; an extra invalid ETA request (`items=0`, HTTP 422) was checked separately for error counting/logging.

Results (actual):
- Requests: 200 benchmark requests, 100 ETA successes, 100 cancel-risk successes, 0 benchmark errors.
- Extra validation check: 1 request, status 422; isolated snapshot totals after it: `total_prediction_requests=201`, `total_errors=1`.
- Exactly one structured JSON record per request verified (200 benchmark records + 1 validation-error record).
- Cancel rolling gauge (window 100): observations `100`, positive flag count `24`, flagged share `0.24`; logged flags agreed with actual returned flags and threshold rule (`>= 0.09`).
- Latencies finite and nonnegative; no prohibited/sensitive fields or sampled IDs/emails found in log audit.

Latency (milliseconds, per-request middleware `time.perf_counter()`, startup excluded):

| scope | observations | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|
| overall_200 | 200 | 7.373149999921225 | 8.873925000011694 | 11.823011000314846 |
| predict_eta_100 | 100 | 7.400899999993271 | 9.05428500011567 | 38.45489099994666 |
| predict_cancel_risk_100 | 100 | 7.333250000101543 | 8.71645499994429 | 9.02717300008135 |

P99 matters more than average latency because it captures the slow tail that users actually experience during worst-case requests, which averages can hide.

Benchmark limitations: sequential in-process TestClient workload on one local Windows machine; no network/concurrency/load; includes app route+model inference time but excludes process/model startup; not a production load-test result.

### Separate real support smoke checks
- Existing `tests/api_checks.py` was run after Task 4 instrumentation (real local guarded support flow) and passed: benign refund-timeline answer, prompt-injection refusal with RAG skipped, and out-of-scope similarity refusal preserved. This confirms support instrumentation did not break approved guardrail behavior; support logs remain categorical/safe (no question/answer text).

### Docker compatibility
- `Dockerfile` updated to `COPY mlops ./mlops` because `app.main.py` now imports `mlops.monitoring`; runtime log directory is created by the logger when needed.
- No Docker image rebuild was run during Task 4. The final integration rebuild required to include the new `mlops` package and logging instrumentation was completed in F3 and is recorded in the Task 2 final verified rebuild subsection.

### Task 4 verification
- `tests/test_monitoring.py`: 9 focused checks passed (counters/error counting, rolling gauge eviction/correctness, percentile/empty-state handling, JSONL validity, one-record-per-request, privacy-safe logging, support outcome logging without question/answer, invalid-input handling, existing prediction semantics).
- `tests/api_checks.py`: PASS (API parity + guardrails intact after instrumentation).
- Frozen artifacts re-verified MATCH after Task 4; README unchanged.

### Limitations / notes
- Monitoring is in-process only (no Prometheus/OpenTelemetry/external metrics backend), as allowed.
- `logs/predictions.jsonl` remains local-only (`.gitignore` and `.dockerignore` exclude logs); sample records are included in verification evidence.
- Cancellation confidence is the uncalibrated model probability, not a calibrated production confidence estimate.

## Task 5 - Drift detection

### Scope
- Implemented Task 5 only: `mlops/drift.py` and `tests/test_drift.py`.
- No new dependencies, no model inference/loading, no retraining, no API changes, no Docker rebuild, no README changes, no Task 6 work.

### Methodology (KS / PSI)
- Reference: `data/train.csv` (9,568 rows). Current: `data/test.csv` (2,392 rows), plus an in-memory deterministically shifted test copy (original datasets never overwritten/saved).
- Monitored numeric inputs (all six are frozen model features per Part B contract): `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`. `prep_time_min` and `rider_load` remain marked as model features used under explicit order-time availability assumptions from the Part B leakage register.
- Numeric missing values are ignored independently in each distribution (reference/current sample counts reported per feature).
- KS: two-sample Kolmogorov-Smirnov statistic and p-value computed with `scipy.stats.ks_2samp` (numeric features only; KS not applicable to categorical weather). Extremely small KS p-values (e.g., shifted `distance_km`) are reported as numerical underflow / rounded zero from SciPy, not as an exact mathematical probability of zero.
- PSI numeric binning: reference quantile edges from `numpy.quantile` at 10 equal intervals (11 quantile points), then duplicate edges dropped; actual bin count reported. If one unique edge remains (collapsed/discrete case), a single bin is used and PSI is 0 by definition (`promo_used` collapses to 1 bin). Otherwise interior unique edges are used and outer bins are extended to `-inf/+inf` so values outside the reference range are counted.
- PSI smoothing (corrected): raw share = count/total. Epsilon `1e-4` (assignment value) is added only to zero-proportion bins/categories; nonzero bins/categories are left unchanged. The resulting vector is renormalized to sum to 1 before the natural-log ratio. This makes empty bins finite without perturbing distributions that have no empty bins. PSI = `sum((actual_share_smoothed - expected_share_smoothed) * ln(actual_share_smoothed / expected_share_smoothed))`.
- Weather PSI: four categories in fixed order `clear, rain, heavy_rain, missing`; missing weather is a separate category (not merged into `clear`). Same smoothing convention; no KS.

### Shifted test copy (exact)
- In-memory copy only; original `data/test.csv` unchanged.
- `distance_km`: added `+4.0` to every non-missing value (2,301 rows shifted); 91 missing values preserved.
- `weather`: relabeled rows whose weather was not `heavy_rain` (including missing) to `heavy_rain` using `numpy.random.default_rng(seed=42)` without replacement until heavy_rain reached exactly 25% of 2,392 rows. Original heavy_rain 184; target 598; relabeled 414; selected indices unique and reproducible. All other columns unchanged.

### Weather counts (before/after shift)
| dataset | clear | rain | heavy_rain | missing | total |
|---|---:|---:|---:|---:|---:|
| train reference | 6566 | 2053 | 756 | 193 | 9568 |
| test original | 1670 | 492 | 184 | 46 | 2392 |
| test shifted | 1349 | 408 | 598 | 37 | 2392 |

### Drift table A: train vs original test (corrected smoothing)
| feature | type | model_feature_status | reference_count | current_count | bin_or_category_count | ks_statistic | ks_pvalue | psi | status |
|:----------------|:------------|:------------------------------|------------------:|----------------:|------------------------:|---------------:|------------:|---------:|:---------|
| items | numeric | model_feature | 9568 | 2392 | 6 | 0.008048 | 0.99962 | 0.000744 | no_drift |
| order_value_inr | numeric | model_feature | 9568 | 2392 | 10 | 0.013273 | 0.886114 | 0.001676 | no_drift |
| distance_km | numeric | model_feature | 9180 | 2301 | 10 | 0.014177 | 0.847073 | 0.003085 | no_drift |
| prep_time_min | numeric | model_feature_with_assumption | 9282 | 2318 | 10 | 0.014361 | 0.832381 | 0.002971 | no_drift |
| rider_load | numeric | model_feature_with_assumption | 9287 | 2314 | 5 | 0.004769 | 1.0 | 0.000899 | no_drift |
| promo_used | numeric | model_feature | 9568 | 2392 | 1 | 0.008048 | 0.99962 | 0.0 | no_drift |
| weather | categorical | model_feature_categorical | 9568 | 2392 | 4 | n/a | n/a | 0.000682 | no_drift |

### Drift table B: train vs shifted test (corrected smoothing)
| feature | type | model_feature_status | reference_count | current_count | bin_or_category_count | ks_statistic | ks_pvalue | psi | status |
|:----------------|:------------|:------------------------------|------------------:|----------------:|------------------------:|---------------:|------------:|---------:|:------------------|
| items | numeric | model_feature | 9568 | 2392 | 6 | 0.008048 | 0.99962 | 0.000744 | no_drift |
| order_value_inr | numeric | model_feature | 9568 | 2392 | 10 | 0.013273 | 0.886114 | 0.001676 | no_drift |
| distance_km | numeric | model_feature | 9180 | 2301 | 10 | 0.617845 | 0.0 (numerical underflow / rounded zero) | 4.893891 | significant_drift |
| prep_time_min | numeric | model_feature_with_assumption | 9282 | 2318 | 10 | 0.014361 | 0.832381 | 0.002971 | no_drift |
| rider_load | numeric | model_feature_with_assumption | 9287 | 2314 | 5 | 0.004769 | 1.0 | 0.000899 | no_drift |
| promo_used | numeric | model_feature | 9568 | 2392 | 1 | 0.008048 | 0.99962 | 0.0 | no_drift |
| weather | categorical | model_feature_categorical | 9568 | 2392 | 4 | n/a | n/a | 0.232294 | significant_drift |

### Acceptance criteria
- Original comparison: no feature has PSI > 0.20 (max PSI 0.003085). PASS.
- Shifted comparison: `distance_km` PSI 4.893891 > 0.20. PASS.
- Weather also shows significant drift after the prescribed relabeling (PSI 0.232294); this is reported as observed, not used to change the required method.

### Interpretation and limitations
- The original train-vs-test comparison shows no material distribution drift (all PSI < 0.01), consistent with a random split from the same synthetic generation process.
- The shifted copy confirms the detector responds to the prescribed distribution changes: distance shift is extreme (all non-missing values moved above the upper reference bins) and weather shift crosses the significant threshold.
- PSI/KS detect input-distribution drift only; they do not prove model-performance degradation. `prep_time_min`/`rider_load` are monitored as model inputs under documented availability assumptions. Promo_used is a low-cardinality binary feature whose reference quantiles collapse to one effective bin (PSI 0 by definition), so it has limited drift sensitivity under this quantile-binning rule.
- Corrected smoothing changed PSI values only slightly (no empty bins in original distributions; shifted distance/weather contain empty/shifted bins where epsilon applies).

### Proposed retraining rule
Trigger a retraining review when the same monitored feature shows PSI > 0.2 (or PSI 0.1-0.2 for two consecutive scheduled checks) alongside corroborating production signals such as prediction-error or latency degradation, but do not retrain automatically on drift alerts alone.
Any candidate retrained model must pass the frozen release gates and offline performance validation on approved evaluation data before replacing the deployed model.

### Task 5 verification (corrected smoothing rerun)
- `python -m mlops.drift` exit `0` (both acceptance checks passed).
- `tests/test_drift.py` exit `0` (13 passed): identical/shifted PSI, duplicate-edge collapse, single-bin promo_used, no-empty-bins-no-smoothing-change, empty-bin smoothing finite, out-of-range handling, missing numeric handling, 4-category weather including missing, classification boundaries, exact 414-row/+4 km shifts, deterministic reproduction, frozen dataset preservation.
- Frozen model/data/threshold SHA-256 values re-verified MATCH after Task 5 correction; README unchanged.
## Task 6 - Responsible AI

### Scope
- Implemented Task 6 only: mlops/fairness.py, tests/test_fairness.py, docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md; appended Task 6 evidence to this report and docs/verification_log.md.
- No retraining, no new dependencies, no API/RAG/threshold changes, no Docker rebuild, no README edits, no Task 7.

### 1) Fairness evaluation (frozen cancellation model, test set)

- Artefacts: models/cancel_pipeline.joblib (loaded for inference only) + models/cancel_threshold.json threshold 0.09.
- Evaluated on all 2392 frozen test rows (data/test.csv) using positive-class probability >= 0.09.
- Aggregate confusion reproduced exactly: TN=1842, FP=393, FN=60, TP=97 (matches Task 14/16 test operating point).

#### Per-city fairness table (all 5 canonical cities)
| city | n_orders | actual_cancellations | TN | FP | FN | TP | selection_rate | TPR | FPR | precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 394 | 91 | 13 | 20 | 0.214286 | 0.606061 | 0.187629 | 0.180180 |
| Delhi | 450 | 25 | 362 | 63 | 11 | 14 | 0.171111 | 0.560000 | 0.148235 | 0.181818 |
| Hyderabad | 426 | 29 | 336 | 61 | 9 | 20 | 0.190141 | 0.689655 | 0.153652 | 0.246914 |
| Mumbai | 525 | 29 | 382 | 114 | 9 | 20 | 0.255238 | 0.689655 | 0.229839 | 0.149254 |
| Pune | 473 | 41 | 368 | 64 | 18 | 23 | 0.183932 | 0.560976 | 0.148148 | 0.264368 |

#### Fairness measures
- Demographic parity difference (max-min selection rate): 0.084127 (max Mumbai 0.255238, min Delhi 0.171111).
- Equal opportunity difference (max-min TPR): 0.129655 (max Hyderabad/Mumbai 0.689655, min Delhi 0.560000).
- Selection ratio (min/max selection rate): 0.670398; **below 0.80 flag = true** (0.80 threshold).

#### Interpretation (honest)
- Disparities are present: Mumbai has the highest selection rate (25.52%) and highest FPR (22.98%), while Delhi has the lowest selection/TPR. Pune has the highest cancellation base rate in this test slice (41/473) but a lower selection rate than Mumbai.
- Positive counts per city are small (25-41 actual cancellations; TP 14-23), so TPR/FPR/precision are unstable and should not be over-interpreted as stable real-world fairness measures.
- Data is synthetic and city is only one fairness dimension; no demographic/person-level attributes were evaluated. The result is a diagnostic signal, not proof of real-world harm or absence of harm.
- Undefined denominators are handled explicitly by mlops/fairness.py (safe_div returns None, rendered as undefined (denominator=0)); no undefined metric occurred in this run.

#### Mitigation and trade-off (proposed only; not implemented)
- Mitigation: add a human-review calibration step for flagged orders in high-selection segments (e.g., Mumbai) using the existing risk bands, plus offline monitoring of per-city selection/TPR/FPR before any threshold change.
- Trade-off: increases operational review load and may slow proactive outreach; it can reduce unjustified customer friction but may miss some cancellations if reviewers override flags. No city-specific thresholds were tuned or applied on test results.

### 2) Privacy assessment

#### Definitions
- Pseudonymisation: replacing direct identifiers with artificial IDs/tokens so records are less directly linkable without additional information kept separately.
- Anonymisation: irreversibly transforming data so individuals cannot be identified directly or indirectly by reasonably likely means.

#### Privacy classification table (every column/key; 38 fields total across 8 files)
| Dataset | Column/key | Classification | Reason | Recommended handling |
|---|---|---|---|---|
| orders.csv | order_id | Direct identifier (synthetic) | Unique row/order identifier; direct lookup key in synthetic system. | Do not log; if needed internally, pseudonymize/tokenize and restrict access. |
| orders.csv | customer_id | Direct identifier (synthetic) | Unique customer key; links orders to a person/account in real systems. | Do not log; pseudonymize before analytics; never expose in support outputs. |
| orders.csv | restaurant_id | Quasi-identifier / join key (synthetic) | Not a person ID, but can link to a specific restaurant and combine with time/location. | Keep as controlled internal key; avoid raw exposure in public logs; aggregate where possible. |
| orders.csv | order_ts | Quasi-identifier | Timestamp can contribute to re-identification when combined with other attributes. | Minimize precision where possible; do not log raw request timestamps in prediction logs. |
| orders.csv | city | Quasi-identifier | Coarse location attribute; low risk alone but linkable in combination. | Retain for modeling/monitoring aggregates; avoid combining with IDs in logs. |
| orders.csv | items | Non-identifying | Order-size attribute, not an identifier. | Retain as needed for model; minimize in logs. |
| orders.csv | order_value_inr | Non-identifying | Transaction amount; sensitive in some contexts but not an identifier alone. | Retain for model; avoid logging raw values with identifiers. |
| orders.csv | distance_km | Quasi-identifier (contextual) | Location-derived distance can aid linkage with place/time in small groups. | Retain for model; avoid raw logging; aggregate for reporting. |
| orders.csv | prep_time_min | Non-identifying | Operational estimate. | Retain; minimize exposure. |
| orders.csv | rider_load | Non-identifying | Operational workload count. | Retain; minimize exposure. |
| orders.csv | weather | Non-identifying | Context category. | Retain. |
| orders.csv | payment_mode | Non-identifying | Payment category; no account number. | Retain; do not add payment identifiers. |
| orders.csv | promo_used | Non-identifying | Boolean/categorical flag. | Retain. |
| orders.csv | delivery_time_min | Non-identifying outcome | Delivery duration outcome/label. | Keep only in training/evaluation datasets; never as API input. |
| orders.csv | cancelled | Non-identifying outcome (sensitive context) | Outcome label; may be sensitive in context but not an identifier. | Keep for training/evaluation; exclude from inference inputs/logs except aggregate metrics. |
| orders.csv | refund_issued | Non-identifying outcome (sensitive/leakage) | Post-outcome/refund status; leakage for order-time prediction. | Exclude from model inputs; restrict access; aggregate reporting only. |
| restaurants.csv | restaurant_id | Quasi-identifier / join key (synthetic) | Stable restaurant key; linkable to a specific venue. | Internal key only; do not expose in prediction logs. |
| restaurants.csv | cuisine | Non-identifying | Category attribute. | Retain. |
| restaurants.csv | rating | Non-identifying | Aggregate rating value. | Retain. |
| restaurants.csv | avg_prep_min | Non-identifying | Aggregate operational metric. | Retain. |
| restaurants.csv | price_tier | Non-identifying | Category attribute. | Retain. |
| customers.csv | customer_id | Direct identifier (synthetic) | Unique customer key. | Do not log; pseudonymize/tokenize for analysis; strict access control. |
| customers.csv | city | Quasi-identifier | Coarse location; linkable with other attributes. | Aggregate/minimize. |
| customers.csv | monthly_orders | Quasi-identifier (behavioral) | Behavioral profile value; can contribute to linkage in small populations. | Aggregate for analytics; avoid raw per-customer exports. |
| customers.csv | avg_order_value_inr | Quasi-identifier (behavioral) | Behavioral spending profile; linkable in combination. | Aggregate/minimize. |
| customers.csv | promo_share | Quasi-identifier (behavioral) | Behavioral profile value. | Aggregate/minimize. |
| customers.csv | late_night_share | Quasi-identifier (behavioral) | Behavioral profile value. | Aggregate/minimize. |
| anomaly_truth.csv | order_id | Direct identifier (synthetic) | Links anomaly label to specific order. | Keep restricted to evaluation; do not log. |
| interactions.csv | user_id | Direct identifier (synthetic) | User/account key. | Pseudonymize/tokenize; do not use in prediction logs. |
| interactions.csv | restaurant_id | Quasi-identifier / join key (synthetic) | Restaurant key; linkable. | Internal key only. |
| interactions.csv | rating | Non-identifying | User feedback score; not identifying alone. | Retain/aggregate. |
| tickets.csv | ticket_id | Direct identifier (synthetic) | Unique ticket record key. | Pseudonymize/tokenize; restrict access. |
| tickets.csv | text | Potentially identifying / sensitive free text | Free text may contain names, phone numbers, addresses, order details, or other personal info in real deployments. | Treat as sensitive; redact/minimize before storage/logging; no raw text in monitoring logs. |
| tickets.csv | category | Non-identifying | Operational label. | Retain. |
| help_center.json | doc_id | Non-identifying | Policy document identifier. | Retain. |
| help_center.json | text | Non-identifying policy text | Policy content, not user personal data (still review for accidental secrets). | Retain with version control/review. |
| golden_set.json | question | Potentially identifying / sensitive free text (if real) | Evaluation question; synthetic here but real user questions can contain PII. | Treat real questions as sensitive; do not log raw questions in production monitoring. |
| golden_set.json | expected_doc_id | Non-identifying | Evaluation label/reference key. | Retain. |

Coverage check: 16 (orders) + 5 (restaurants) + 6 (customers) + 1 (anomaly_truth) + 3 (interactions) + 3 (tickets) + 2 (help_center) + 2 (golden_set) = **38 field entries** (all columns/keys covered).

#### Logging privacy decision (verified)
- Prediction logs must exclude identifiers entirely (no pseudonymized IDs) because individual-level linkage is unnecessary for aggregate monitoring and still creates re-identification risk when joined with other data.
- mlops/monitoring.py enforces an explicit allow-list (	imestamp, model_version, endpoint, outcome, prediction, confidence, confidence_type, latency_ms, status_code, error_category) and rejects non-allow-listed prediction keys; it records only ETA minutes or binary cancel flag as prediction. app/main.py passes no raw request body/question/answer/IDs/IP/auth/exception text.
- Existing implementation follows this decision (verified by code inspection; Task 4 tests previously passed and no Task 6 code changed logging behavior).

#### Retention / access / minimisation (reasonable demo controls)
- Data minimisation: collect/log only fields required for model operation and aggregate monitoring; do not store raw prompts/questions/bodies in prediction logs.
- Retention: keep raw operational/PII-prone records only for the minimum period needed for support, fraud/safety, or model evaluation; rotate/purge JSONL logs on a defined schedule (project demo: keep short-lived local logs only).
- Restricted access: least-privilege access to datasets/logs/artefacts; separate training data from runtime logs; audit access for sensitive tables.
- No legal compliance claim is made (not a GDPR/CCPA determination), and this is not comprehensive PII protection.

### 3) Model cards
- Created docs/model_card_eta.md and docs/model_card_cancel_risk.md using actual verified evidence (Task 6 did not recompute training metrics; it reused approved Part B/Part E evidence and Task 6 fairness results).
- ETA card includes: Lasso model/versioning, intended/prohibited uses, frozen split/protocol, raw+engineered feature assumptions (prep_time_min/\rider_load), overall metrics (RMSE 4.914220, MAE 3.543929, R² 0.888985, 66.68% vs baseline 14.749624), city and missing-distance segment metrics, limitations, monitoring/human oversight.
- Cancellation card includes: logistic model + threshold 0.09/versioning, intended/prohibited uses, data/protocol, inputs/assumptions, overall metrics (PR-AUC 0.329525, recall 0.617834, precision 0.197959, cost/1000 INR 5474.50, confusion 1842/393/60/97), city fairness table/summary, imbalance/FP/uncalibrated-probability explanation, why neural challenger not selected, monitoring/human oversight.

### 4) Architecture decision records and risk register
- Created docs/decisions.md with 5 ADR-style records (>=3 required): simple auditable models, cost-optimized threshold, local CPU evidence-constrained RAG, privacy-safe logging, lightweight monitoring/gated replacement.
- Risk register includes severity/existing mitigation/residual risk/recommended action for required items: ETA missing-distance/city errors; cancellation false positives/fairness disparities; training-serving input assumptions; data drift; RAG retrieval misses/wrong policy selection; one known OOS acceptance; two missed injection attacks and benign false positives; limited harmful-content/output-masking heuristics; automated judge errors and same-model judging bias; small synthetic evaluation datasets; container support-resource availability; process-local monitoring/untested production scalability.

### 5) Human oversight policy

#### Threshold derivation (training OOF only; no test optimization)
- Lower threshold (frozen): 0.09 (Task 14 minimum training-OOF business cost; cost/1000 INR 5664.19 on pooled OOF).
- Upper threshold (defensible, training-only): 0.20 from the same Task 14 OOF sweep. Rationale: at 0.20 OOF precision improves to 0.3050 (vs 0.1894 at 0.09) and flagged volume drops to 600/9568 (6.27%) from 1980/9568 (20.69%) at 0.09, while OOF cost/1000 is INR 6209.76 (higher than 0.09 but still below 0.50 default INR 7523.52). This reserves scarce human support calls for higher-confidence cases. Selected using training-only sweep evidence; held-out test was not used for threshold choice.

#### Three-band action policy (mutually exclusive, exhaustive)
- Low risk [0.00, 0.09): no proactive intervention; standard order tracking.
- Medium risk [0.09, 0.20): proactive confirmation message (automated/app/SMS) asking customer to confirm intent; no auto-cancel.
- High risk [0.20, 1.00]: human support call / manual review before dispatch escalation; offer assistance; no auto-cancel.

#### Applied to frozen test probabilities (reporting only; boundaries fixed)
| band | probability_interval | order_count | expected_orders_per_1000 | actual_cancellations | observed_cancellation_rate | proposed_intervention | estimated_cost_implication |
|---|---|---:|---:|---:|---:|---|---|
| low | [0.00, 0.09) | 1902 | 795.151 | 60 | 0.031546 | No proactive intervention; standard order tracking. | No additional outreach cost. |
| medium | [0.09, 0.20) | 329 | 137.542 | 38 | 0.115502 | Proactive confirmation message (automated/app/SMS) asking customer to confirm intent; no auto-cancel. | Low-cost automated message; no rider dispatch decision automated. |
| high | [0.20, 1.00] | 161 | 67.308 | 59 | 0.366460 | Human support call / manual review before dispatch escalation; offer assistance, do not auto-cancel. | Higher human-review/contact cost; reserved for highest-risk cases. |

Band totals: counts sum to 2392; expected per-1000 sum 1000.001 (rounding tolerance OK).

#### Cost/oversight notes
- Existing classification-cost assumptions are FN=INR 120, FP=INR 15 (Task 14/threshold artifact) and are distinct from intervention costs.
- Actual intervention costs/effectiveness are unknown in this synthetic project; no savings claim is made. Message/call costs should be measured before production use.
- Human oversight: agents review high-risk cases, can override/escalate, and must preserve customer dignity (non-accusatory messaging, clear options). **Prohibition:** do not automatically cancel orders based solely on predicted risk.
- These oversight bands are a documented policy layer; the frozen API flag remains the Task 14/Task 1 rule (probability >= 0.09).

### 6) Verification
- python -m mlops.fairness exit 0 (tables/summary produced).
- tests/test_fairness.py exit 0 (7 passed): confusion counts, metric formulas, undefined denominators, selection-ratio threshold flag, risk-band boundaries/exhaustiveness, per-1000 volume totals, real-test aggregate/city/band consistency.
- Frozen artifact SHA-256 values re-verified MATCH after Task 6; README unchanged.

## Task 7 - Final documentation and repository readiness

### Documentation and layout
- README and data dictionary are complete: six preserved sections cover project overview, corrected data dictionary, actual repository layout, environment/free-path choices, reproduction commands, and API running guidance. Corrected KNN evidence (`K=11`, CV RMSE `7.054709`), model configurations, historical metrics, and all 15 fenced code blocks were preserved.
- The repository uses the actual modular layout documented in README: `app/`, `src/`, `scripts/`, `guardrails/`, `mlops/`, `prompts/`, `models/`, `data/`, `reports/`, `experiments/`, `docs/`, `tests/`, plus `Dockerfile`, `.dockerignore`, and requirements. Predictive, RAG, guardrail, serving, monitoring, drift, fairness, and gate code are separated into their corresponding modules.
- Reproduction instructions distinguish full regeneration in a separate working copy from the safe frozen-artifact/verification-only path. Free-path choices are local CPU-only PyTorch, pinned requirements, local Hugging Face models with possible one-time downloads, and the local Chroma index; no paid API is required.
- The 120 injected abnormal-basket anomalies are explicitly documented as retained during Part A cleaning/splitting for Part C ground-truth evaluation.

### Git history and submission status
- Current Git history contains `14` meaningful commits across `8` distinct calendar days: `2026-12-03`, `2026-12-04`, `2026-12-05`, `2026-12-06`, `2026-12-09`, `2026-12-11`, `2026-12-12`, and `2026-12-16`.
- All 14 commit messages contain at least five words (`COMMIT_MESSAGES_UNDER_5_WORDS=0`).
- HEAD remains `a621bda`. Final commit and push remain pending; submission is not claimed.

### Final integration verification
- F1-F3 are complete: repository/documentation audit, selected regression verification, stale assertion correction, runtime integration evidence, and final Docker rebuild/verification all passed. Final result: `83/83` selected checks across 11 modules with exit `0`.
- Final Docker image `sha256:98fa9ba26307837ed623fc5417bb54e963a45f6dd7d64683e1d21e44c00e4b03` passed localhost-only startup, health, endpoint, parity, invalid-input, structured-logging, CPU-only runtime, cleanup, and preservation checks. Detailed F1-F3 evidence is in `docs/verification_log.md`.
- No retraining, threshold tuning, dependency changes, expensive experiment reruns, staging, committing, pushing, or submission occurred during final documentation synchronization.

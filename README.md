# Zomato Order Intelligence (Academic ML/LLM Project)

## 1. Project overview
This repository implements an end-to-end, fictional academic exercise for Zomato-style order intelligence using synthetic data and synthetic policies. It is not an actual Zomato production system and does not contain real customer data.

- **Part A - Data & EDA:** generate/clean/audit raw orders data, split and impute, perform merge/NumPy checks, EDA, and hypothesis tests.
- **Part B - Predictive modelling:** build and evaluate ETA and cancellation-risk models (baselines, feature engineering, linear/KNN/regularised/tree/tuned models), run leakage checks and threshold/SHAP analysis, train a neural cancellation challenger, and save frozen model artifacts.
- **Part C - Customer intelligence:** customer segmentation, anomaly detection with ground-truth evaluation, and a simple recommender.
- **Part D - Support assistant:** ticket triage, local RAG retrieval/generation over the help-centre corpus, guardrails, and end-to-end assistant evaluation including genuine human-vs-judge comparison.
- **Part E - Serving & responsible AI:** FastAPI serving, release gates, request monitoring, drift checks, fairness/oversight analysis, and API verification evidence.

## 2. Data dictionary
The original raw order data is generated deterministically by `python data/generate_data.py` (seed 2026) and written under `data/`. Generator self-report (recorded): `orders.csv` has 12,400 rows (12,000 unique `order_id`, 400 exact duplicates); clean cancellation rate 0.0653 (~6.5%); `interactions.csv` has 19,694 rows over 2,996 of 3,000 panel users and 80 restaurants (sparsity ~0.918); `tickets.csv` has 600 tickets (6 categories, 94-109 each); help-centre corpus has 18 docs and golden set has 16 questions. Structural facts fixed by construction: 400 exact duplicates, 25 orders with zero items, 15 orders with negative distance, 120 injected abnormal-basket anomalies. All 120 injected abnormal-basket anomalies were retained during Part A cleaning and splitting for Part C ground-truth evaluation.

### `orders.csv` (raw, 16 columns)
| Column | Meaning |
| --- | --- |
| `order_id` | Order identifier. |
| `customer_id` | Joins to customers.csv. |
| `restaurant_id` | Joins to restaurants.csv. |
| `order_ts` | Order time stored as text in two formats: YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM. |
| `city` | City with inconsistent case, stray spaces and the spelling Bangalore. |
| `items` | Number of items. |
| `order_value_inr` | Basket value in Indian Rupees; some rows stored as text such as INR 1,240. |
| `distance_km` | Restaurant-to-customer distance in kilometres. |
| `prep_time_min` | Kitchen preparation time in minutes. |
| `rider_load` | Orders already assigned to the rider. |
| `weather` | clear, rain, heavy_rain, or the text NA representing missing weather. |
| `payment_mode` | Payment mode. |
| `promo_used` | Promotional offer used (0/1). |
| `delivery_time_min` | Target of Part B Stage 1 (ETA prediction). |
| `cancelled` | Binary target of Part B Stage 2 (cancellation risk), 0/1. |
| `refund_issued` | Binary field (0/1), recorded after the order outcome; excluded from order-time predictive inputs. |

Raw missing-value columns are `distance_km`, `prep_time_min`, `rider_load` and `weather`. Raw defects intentionally present in `orders.csv` also include mixed timestamp formats, 400 exact duplicate rows, 15 negative `distance_km` values, and 25 zero `items` rows. All 120 injected abnormal baskets were retained during Part A cleaning/splitting for Part C ground-truth evaluation; `anomaly_truth.csv` is the scoring reference only.

### Other original generated files (7)
| File | Row/object count | Key fields | Meaning / notes |
| --- | ---: | --- | --- |
| `data/restaurants.csv` | 240 | `restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3)` | Restaurant master table; `restaurant_id` joins from `orders.csv`. |
| `data/customers.csv` | 1800 | `customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share` | Customer master table with three hidden behavioural segments; used in Part C. |
| `data/interactions.csv` | 19694 | `user_id, restaurant_id, rating (1 to 5)` | Separate rating panel; `user_id` is not `customer_id` (do not join/assume equality with `customers.csv.customer_id`). |
| `data/tickets.csv` | 600 | `ticket_id, text, category` | Support tickets. Six categories: `delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`. |
| `data/help_center.json` | 18 | `doc_id, text` | 18 policy documents used by the Part D support assistant. |
| `data/golden_set.json` | 16 | `question, expected_doc_id` | 16 in-scope golden questions for Part D evaluation. Evaluation file, not a FastAPI runtime support resource. |
| `data/anomaly_truth.csv` | 120 | `order_id` | `order_id` of the 120 orders containing injected abnormal baskets (25 to 39 items, INR 14,000 to 40,000). Used only to score anomaly detectors in Part C. |

### Derived files (not original raw inputs)
- `data/train.csv` (9,568 rows), `data/test.csv` (2,392 rows): deterministic 80/20 train-test split outputs from Part A.
- `data/train_imputed.csv`, `data/test_imputed.csv`: imputed analysis copies produced by Part A.
- `data/oos_questions.json` (8): out-of-scope questions used for Part D RAG/guardrail evaluation. Not a FastAPI runtime support resource.

## 3. Repository structure
Actual repository layout (relevant files/folders):

```text
.
├── README.md
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── app/
│   ├── main.py                 # FastAPI app (lifespan load, /health /info /predict/* /support/ask)
│   ├── schemas.py              # Pydantic request/response schemas
│   ├── local_llm.py
│   ├── rag_assistant.py
│   └── support_service.py
├── data/
│   ├── generate_data.py
│   ├── orders.csv ... anomaly_truth.csv   # original generated data files
│   ├── train.csv, test.csv, *_imputed.csv # derived (Part A)
│   └── oos_questions.json                 # derived OOS eval questions
├── src/
│   ├── cleaning.py
│   └── features.py
├── scripts/                    # Part A-E runnable entry points / helpers
├── mlops/
│   ├── pipeline_gates.py
│   ├── monitoring.py
│   ├── drift.py
│   └── fairness.py
├── guardrails/
│   ├── input_guard.py
│   └── output_guard.py
├── prompts/
│   ├── rag_answer.txt
│   ├── rag_answer_evidence.txt
│   ├── security_classifier.txt
│   ├── security_classifier_fewshot.txt
│   └── ...
├── models/                     # frozen model artifacts / thresholds / support model files
├── reports/                    # Part A-E markdown reports
├── experiments/                # metrics logs, eval JSON/JSONL, human review
├── docs/                       # verification log, model cards, decisions
├── tests/                      # pytest + API/gate/monitoring/drift/fairness checks
├── logs/                       # .gitkeep committed; runtime JSONL logs are generated locally
└── chroma_store/               # local ChromaDB persistence (git-ignored)
```

Required deliverable locations are present (including `data/generate_data.py`, `src/cleaning.py`, `src/features.py`, Part A-E reports, `experiments/experiment_log.csv`, frozen `models/` artifacts, prompts, `app/main.py`, guardrails, MLOps modules, `Dockerfile`, `docs/` model cards/decisions/verification log, and `logs/`). `chroma_store/` and `logs/predictions.jsonl` are runtime-generated and git-ignored; `logs/.gitkeep` is committed. Local virtual environments and caches (`.venv/`, `.pytest_cache/`) are not part of the deliverable.

## 4. Environment and free-path choices
Tested environment (actual): Windows (win32), Python 3.12.10 (`.\.venv\Scripts\python.exe --version`), CPU-only execution. PowerShell commands are shown below.

- **Dependency source of truth:** `requirements.txt` (pinned, exact tested versions). Install with Python 3.12 + pip. CPU-only PyTorch is installed from the official PyTorch CPU index (see command in Section 5); `xgboost` is pinned in `requirements.txt` and its wheel may pull an NCCL runtime dependency as a transitive package (separate from the CPU-only PyTorch choice).
- **ML/data stack:** numpy, pandas, scipy, scikit-learn, xgboost, torch (CPU-only), joblib, imbalanced-learn, shap (as pinned in `requirements.txt`).
- **NLP/support stack (local/free-path):** `sentence-transformers/all-MiniLM-L6-v2` (embeddings), `Qwen/Qwen2.5-0.5B-Instruct` (local generation/classification), `cross-encoder/ms-marco-MiniLM-L6-v2` (reranker), `rank-bm25` (lexical retrieval), `chromadb` (local vector store). These are real local model/inference components; no paid API is required. First run may download model weights to the local Hugging Face cache.
- **API stack:** FastAPI + Starlette + Uvicorn + Pydantic + httpx (pinned in `requirements.txt`).
- **Docker:** `Dockerfile` provided (`python:3.12-slim`, CPU-only torch install, copies `app/src/guardrails/mlops/prompts`, `data/restaurants.csv`, `data/help_center.json`, and `models/`; runs `uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1`). The final image was rebuilt from the repository root with the existing Dockerfile and verified successfully: build exit 0 in 4.84 s, image `sha256:98fa9ba26307837ed623fc5417bb54e963a45f6dd7d64683e1d21e44c00e4b03` (`3,203,485,167` bytes), localhost-only startup, health 200, `GET /` and `/info` 200, predictive parity 0.0 for ETA/cancel, invalid `items=0` 422, and one safe JSONL record per monitored request.
- **Container/runtime support note:** `data/golden_set.json`, `data/oos_questions.json`, and `chroma_store/` are evaluation/index-build artifacts and are intentionally not copied by the Docker image. Real local `/support/ask` inference was verified in F2 (benign support, injection refusal, out-of-scope refusal); live `/support/ask` inference was **not** executed inside the final Docker container, and no container model downloads or Chroma rebuild occurred. If required support resources are unavailable, `/support/ask` returns the exact unavailable refusal (`"I don't have information about that. Please contact support."`, `refused=true`).

## 5. Reproduction instructions
Run from repository root. PowerShell-compatible commands below are for the tested Windows environment. Set `PYTHONPATH` once per shell before running Python entry points.

### Environment setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "."
python -m pip install --upgrade pip
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt
```
Expected result (tested): `.\.venv\Scripts\python.exe --version` reports `Python 3.12.10`; dependency check `python -m pip check` reports `No broken requirements found.`

Full reproduction vs frozen artefacts:
- **Full reproduction** regenerates datasets/models/reports and should be run in a **separate working copy** (many scripts write outputs). It also requires one-time local Hugging Face model downloads for Part D/E support components.
- **Frozen-artefact / verification-only** path uses committed `data/*`, `models/*`, `experiments/*`, prompts, and reports; this is the safe path when preserving current evidence.

### Original dataset generation (regenerates `data/*.csv` + help/golden JSON)
```powershell
python data/generate_data.py
```
Expected result (generator self-report): `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400` (same run also reports `cancel rate (clean): 0.0653 | restaurants 240 | customers 1800`; `interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16`).

### Part A (cleaning, audit, split/impute, merge/NumPy, EDA, hypothesis tests)
```powershell
python scripts/partA_clean_and_audit.py
python scripts/partA_split_outliers_impute.py
python scripts/partA_merge_analysis.py
python scripts/partA_eda.py
python scripts/partA_hypothesis_tests.py
```
Expected results (saved evidence):
- `partA_clean_and_audit.py`: `Final cleaned row count: 11,960`
- `partA_split_outliers_impute.py`: `PASS - saved train.csv, test.csv, train_imputed.csv and test_imputed.csv`
- `partA_merge_analysis.py`: `PASS - 5x3 mean matrix matches pandas (max abs diff=0.000e+00 <= 1e-06)`
- `partA_eda.py`: `Updated audit report: reports\partA_data_audit.md`
- `partA_hypothesis_tests.py`: `Updated audit report: reports\partA_data_audit.md`

### Part B (all required stages)
Stage 1 (ETA): baseline/features/linear+KNN/regularisation/trees+tuning/residuals/save.
```powershell
python scripts/partB_eta_baseline.py
python scripts/partB_eta_linear_knn.py
python scripts/partB_eta_regularisation.py
python scripts/partB_eta_tree_ensembles.py
python scripts/partB_eta_tuning.py
python scripts/partB_eta_residual_analysis.py
python scripts/partB_eta_save_model.py
```
Expected results:
- `partB_eta_baseline.py`: `full column rank             : True` (baseline sanity; baseline test RMSE 14.749624 min, target <=10.324737 min recorded in report)
- `partB_eta_linear_knn.py`: `Selected k = 11, because it has the lowest mean cross-validated RMSE (7.054709 minutes).`
- `partB_eta_regularisation.py`: `Selected lasso alpha = 0.002154434690031882 (CV RMSE = 4.924205 minutes).`
- `partB_eta_tree_ensembles.py`: prints the Task 5 OOB/validation R^2 comparison table.
- `partB_eta_tuning.py`: `Saved experiment log: ...\experiments\experiment_log.csv (89 rows)`
- `partB_eta_residual_analysis.py`: `Test residual mean/std (all 2392 rows): -0.031496 / 4.914273 minutes.`
- `partB_eta_save_model.py`: `PASS: saved ETA pipeline matches selected Task 6 config and reproduces the frozen test-set metrics on the held-out test set.`

Stage 2 (cancellation risk): baseline/leakage/logistic+DT/comparison/threshold/SHAP/save.
```powershell
python scripts/partB_cancel_baseline.py
python scripts/partB_cancel_leakage_audit.py
python scripts/partB_cancel_logistic.py
python scripts/partB_cancel_decision_tree.py
python scripts/partB_cancel_comparison.py
python scripts/partB_cancel_threshold.py
python scripts/partB_cancel_shap.py
python scripts/partB_cancel_save_model.py
```
Expected results:
- `partB_cancel_baseline.py`: `no_skill_pr_auc_average_precision=0.065635451505`
- `partB_cancel_leakage_audit.py`: `test_roc_auc_with_leakage_only=0.997799642293` (leakage demo only; not used for selection)
- `partB_cancel_logistic.py`: `Logistic regression (default) AUCs: PR-AUC=0.329525, ROC-AUC=0.812260`
- `partB_cancel_decision_tree.py`: `Decision tree (controlled depth=4) AUCs: PR-AUC=0.260419, ROC-AUC=0.826110`
- `partB_cancel_comparison.py`: `Selected approach: A_logreg_default (mean CV PR-AUC=0.265118)`
- `partB_cancel_threshold.py`: `recommended_threshold=0.09 | minimum_business_cost_per_1000_inr=5664.19`
- `partB_cancel_shap.py`: produces SHAP summary evidence (`saved_plot=models/cancel_shap_summary.png`, existing plot evidence).
- `partB_cancel_save_model.py`: `PASS: saved frozen pipeline reproduces Task 14 probabilities/metrics and threshold-rule flags.`

Stage 3 (neural challenger): architecture/loss+optimizer/training/checkpoint+comparison.
```powershell
python scripts/partB_neural_architecture.py
python scripts/partB_neural_loss_optimizer.py
python scripts/partB_neural_training.py
python scripts/partB_neural_checkpoint.py
python scripts/partB_neural_comparison.py
```
Expected results (labelled by stage):
- `partB_neural_architecture.py`: `Input dim: 32` (actual fitted preprocessing output).
- `partB_neural_loss_optimizer.py`: `pos_weight: 14.284345` (full-training verification value 14.284345047923; Task 19 fitting-partition operational weight is recalculated separately as 14.277445109780).
- `partB_neural_training.py`: two-epoch loop-verification demo only (fresh seeded model, not final training): epoch 1 val PR-AUC `0.145516727636`, epoch 2 val PR-AUC `0.170635857592`.
- `partB_neural_checkpoint.py`: final Task 20 full training/checkpoint (fresh seeded model): `Selected checkpoint: best-by-validation (epoch 20, val_pr_auc=0.273851)`; stopped at epoch 28 by early-stopping patience (best is epoch 20, not final epoch). Checkpoint saved to `models/cancel_mlp.pt`.
- `partB_neural_comparison.py`: `comparison_decision=keep_frozen_logistic_regression_threshold_0_09_as_official_model`

### Part C (segmentation, anomaly detection, recommender)
```powershell
python scripts/partC_segmentation.py
python scripts/partC_anomaly_detection.py
python scripts/partC_recommender.py
```
Expected results:
- `partC_segmentation.py`: `Selected K=3 because both the WCSS elbow and the Dunn-index maximum agree.`
- `partC_anomaly_detection.py`: anomaly scoring on 11,960 cleaned rows (120 truth anomalies): Z-score F1 `1.0` (TP 120, FP 0, FN 0); IQR F1 `0.869565` (TP 120, FP 36, FN 0); Isolation Forest (contamination `0.01`, `n_estimators=100`, `random_state=42`) F1 `0.975` (TP 117, FP 3, FN 3).
- `partC_recommender.py`: baseline/global-mean RMSE `1.175105`, item-item CF RMSE `1.005450`, improvement `~14.44%`; top-5 recommendations printed for users 1-3.

### Part D (triage, index build, retrieval, RAG, guardrails, evaluation; plus genuine human evaluation/comparison)
Part D uses real local models (`Qwen/Qwen2.5-0.5B-Instruct`, `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L6-v2`). First run may download model weights.

```powershell
python scripts/partD_ticket_triage.py
python scripts/partD_build_index.py
python scripts/partD_retrieval_eval.py
python scripts/partD_rag_eval.py
python scripts/partD_rag_improve_eval.py
python scripts/partD_guardrails_eval.py --output experiments/partD_guardrails_improved_results.json --max-new-tokens 64
python scripts/partD_assistant_eval.py --report-only
```
Expected results and evidence-preservation notes:
- `partD_ticket_triage.py`: `Updated report: reports\partD_support_assistant.md` (same 100-ticket sample; zero-shot 53%/invalid 6, few-shot 80%/invalid 0).
- `partD_build_index.py`: `Task 2 complete. Collection count=18`.
- `partD_retrieval_eval.py`: `best_by_mean_mrr_then_hit_rate=d_hybrid_rerank`.
- `partD_rag_eval.py` (original/baseline RAG evaluation, retrieval-only baseline + threshold selection): `chosen_threshold=0.25` and writes `experiments/partD_rag_results.jsonl` / summary / report section. This is the original baseline evidence path.
- `partD_rag_improve_eval.py` (refined/final evidence-constrained evaluation): `improvement_mode=evidence_constrained (max_new_tokens=32, top_k=3, context=top-1)` and writes `experiments/partD_rag_improved_results.jsonl` / `experiments/partD_rag_improved_summary.json`. Preserves original baseline files. Final RAG mode uses evidence-constrained policy selection with approved evidence prompt (`prompts/rag_answer_evidence.txt`) and threshold `0.25`.
- Guardrail prompt distinction (verified in code): active corrected prompt is `prompts/security_classifier_fewshot.txt` (default in `guardrails/input_guard.py`, used by `app/support_service.py`); original baseline prompt backup is `prompts/security_classifier.txt` (kept for reference/reproducibility of original evidence).
- `partD_guardrails_eval.py` corrected evaluation (current code): `--output experiments/partD_guardrails_improved_results.json --max-new-tokens 64` stores corrected evidence separately (original `experiments/partD_guardrails_results.json` remains unchanged).
- Original guardrail evaluation reproduction/preservation: the original saved result is preserved at `experiments/partD_guardrails_results.json` (baseline prompt/config evidence). To render the Task 5 report section from that saved original file without model inference: `python scripts/partD_guardrails_eval.py --render-only --results-input experiments/partD_guardrails_results.json --output experiments/partD_guardrails_results.json`. Re-running the full original prompt/config requires the historical prompt selection used for that run; do not overwrite the saved original/corrected result files.
- `partD_assistant_eval.py --report-only`: safe regeneration of the report from saved `experiments/partD_assistant_eval.jsonl` and the existing completed human review (no model calls). Full assistant evaluation in a separate reproduction copy: `python scripts/partD_assistant_eval.py --output experiments/partD_assistant_eval.jsonl --report reports/partD_support_assistant.md --review-output experiments/partD_human_review.md` (this rewrites the human-review sheet; do not reuse prior human ratings for different generated answers without human re-evaluation).

Genuine human evaluation and comparison (no AI-generated ratings, no empty template):
- `experiments/partD_human_review.md` contains a completed human review for 8 seeded questions (`gold_01,gold_02,gold_03,gold_04,gold_05,gold_12,gold_14,gold_16`) with per-question human accuracy (1-5) and reasons.
- Saved comparison result: Human mean (8) `4.25`, Judge mean on same 8 `4.50`, Mean absolute difference `0.50`, Agreement within one point `7/8 = 87.5%`, Exact agreement `6/8 = 75.0%`.
- Preserve original vs refined Part D evaluation configurations: keep `experiments/partD_rag_results.jsonl` (original baseline) and `experiments/partD_rag_improved_results.jsonl` (refined evidence-constrained) distinct; keep original and corrected guardrail result files distinct.

### Part E (release gates, monitoring, drift, fairness, API verification)
```powershell
python -m mlops.pipeline_gates
python -m mlops.pipeline_gates --demo-failure
python scripts/partE_monitoring_eval.py
python -m mlops.drift
python -m mlops.fairness
python tests/api_checks.py
```
Expected results (saved evidence):
- `python -m mlops.pipeline_gates` (passing run): `overall=PASS exit_status=0` (all three gates pass). Data-quality gate evaluates the training split (9,568 rows); model-performance and output-contract gates evaluate the held-out test split (2,392 rows).
- `python -m mlops.pipeline_gates --demo-failure` (deliberate failing run): `overall=FAIL exit_status=1` with `constant_feature_after_preprocessing` for `num__items` in both pipelines (in-memory training copy only; no files modified).
- `python scripts/partE_monitoring_eval.py`: `PASS: benchmark checks completed` (200 valid requests: 100 ETA + 100 cancel).
- `python -m mlops.drift`: `"overall_acceptance": {"table_a_all_no_drift": true, "table_b_distance_significant_drift": true, "table_b_weather_significant_drift": true}`.
- `python -m mlops.fairness`: `"selection_ratio_below_0_80": true` (fairness/oversight summary; 5-city table and bands printed).
- `python tests/api_checks.py`: `PASS: all Part E Task 1 API checks passed` (startup once; ETA/cancel max abs diff 0.0; invalid input 422; support smoke pass).

Reproduction note: `scripts/partE_monitoring_eval.py` and `tests/api_checks.py` start the FastAPI app in-process (TestClient lifespan) and use frozen local artifacts; they do not retrain models. `tests/api_checks.py` also exercises guarded support and may load local HF models/caches.

## 6. Running the API
The FastAPI app loads the frozen predictive artifacts once at startup (`models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`) and keeps support/RAG resources lazy/optional. Health and predictive endpoints remain available even when support resources are unavailable.

### Local (Uvicorn)
```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Interactive docs (when running locally): `http://127.0.0.1:8000/docs` (Swagger UI) and `http://127.0.0.1:8000/redoc`.

### Docker (localhost-only port binding)
```powershell
docker build -t zomato-order-intelligence:local .
docker run --rm -p 127.0.0.1:8000:8000 --name zomato-oi zomato-order-intelligence:local
```
Health check:
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```
Expected result (final verified evidence): build exit `0`, health `status_code=200 body={"status":"ok"}`, `GET /` and `/info` HTTP 200, `POST /predict/eta` and `POST /predict/cancel-risk` HTTP 200 with ETA/cancel offline differences `0.0`, invalid `items=0` HTTP 422, and structured logging of the successful ETA, successful cancellation, and invalid-request records.

Container note (tested vs untested): predictive endpoints, `/health`, `/info`, invalid-input validation and structured logging were verified in-container. Real local `/support/ask` inference passed in F2 (benign, injection refusal and out-of-scope refusal); live `/support/ask` inference was not executed in the final minimal Docker container because `chroma_store/` and evaluation artifacts (`data/golden_set.json`, `data/oos_questions.json`) are intentionally not copied, and no container model downloads or Chroma rebuild occurred. `golden_set.json` and `oos_questions.json` are evaluation files, not missing runtime prerequisites for support answering. Actual FastAPI runtime support dependencies (verified in code): `data/help_center.json`, `models/rag_threshold.json` (threshold config), `prompts/rag_answer_evidence.txt` (final evidence-constrained answer prompt), `prompts/security_classifier_fewshot.txt` (active corrected few-shot security prompt; `prompts/security_classifier.txt` is the original baseline backup), and a built local Chroma collection (`chroma_store/`, collection `help_center_policies`, cosine, embedding model `sentence-transformers/all-MiniLM-L6-v2`) when available. If required support resources are unavailable, `/support/ask` returns the exact refusal string `"I don't have information about that. Please contact support."` with `refused=true`.

### Endpoints (6)
| Endpoint | Method | Description |
| --- | --- | --- |
| `/` | GET | Welcome/info message. |
| `/health` | GET | Liveness check (`{"status":"ok"}`). |
| `/info` | GET | Loaded model versions/paths, frozen cancel threshold, and feature contract summary. |
| `/predict/eta` | POST | Predict ETA minutes from raw order-time fields (engineered features created inside frozen pipeline). |
| `/predict/cancel-risk` | POST | Predict cancellation probability and binary flag (`flag = 1` when `probability >= threshold`, else `0`; threshold from `models/cancel_threshold.json`, frozen 0.09). |
| `/support/ask` | POST | Guarded support answer endpoint; uses retrieval/guardrails when resources available, otherwise returns exact unavailable refusal. |

### Minimal valid request examples (schema-consistent)
`POST /predict/eta` (also valid for `/predict/cancel-risk`; response differs):
```json
{
  "order_ts": "2026-02-10 19:30:00",
  "city": "Bengaluru",
  "items": 2,
  "order_value_inr": 450.0,
  "distance_km": 4.2,
  "prep_time_min": 18.0,
  "rider_load": 2.0,
  "weather": "clear",
  "payment_mode": "upi",
  "promo_used": 0,
  "restaurant_id": 12
}
```
Response shape: ETA returns `{"eta_minutes": <float>, "model_version": "..."}`. Cancel-risk returns `{"cancel_probability": <float>, "flag": 0|1, "threshold": 0.09, "model_version": "..."}`.

`POST /support/ask`:
```json
{
  "question": "How long until my cancelled order's money comes back?"
}
```
Response shape: `{"answer": <string|null>, "refused": <bool>, "sources": [...], "guardrail_decisions": {...}}`.

### Required support-resource initialization / checks
- Actual runtime resources for support answers (code-verified): `data/help_center.json`, `models/rag_threshold.json` (frozen threshold 0.25), `prompts/rag_answer_evidence.txt` (final evidence-constrained prompt), `prompts/security_classifier_fewshot.txt` (active corrected few-shot security prompt), and a built Chroma collection at `chroma_store/` (`help_center_policies`, cosine) with embedding model `sentence-transformers/all-MiniLM-L6-v2`. `data/golden_set.json` and `data/oos_questions.json` are evaluation files only.
- Build/rebuild local index (from repo root, after setting `PYTHONPATH`): `python scripts/partD_build_index.py` (expected result: `Task 2 complete. Collection count=18`).
- Guardrails are in `guardrails/input_guard.py` and `guardrails/output_guard.py`; invalid predictive inputs return HTTP 422 with FastAPI/Pydantic validation detail (invalid weather/items cases return 422).

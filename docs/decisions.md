# Architecture / MLOps Decision Records and Risk Register

Status: Part E Task 6 (local synthetic project). Decisions are lightweight ADR-style records based on verified repo evidence.

## Decision 1 - Simple, auditable baselines for production candidates
- **Context:** Stage 1/2 required interpretable, leak-free, reproducible models on a frozen synthetic split with limited features and class imbalance. Task 6 required a justified selection over more complex alternatives.
- **Decision:** Use **Lasso regression** (`models/eta_pipeline.joblib`) for ETA and **default Logistic Regression** (`models/cancel_pipeline.joblib`, `A_logreg_default`) for cancellation risk as production candidates. Keep XGBoost/MLP as comparison/explanation challengers, not production.
- **Consequence:** Lower complexity and easier debugging/serving (small joblib pipelines, deterministic feature contract). Trade-off: may miss nonlinear interactions; performance depends on feature quality and assumptions (`prep_time_min`, `rider_load` availability).

## Decision 2 - Business-cost-optimized cancellation threshold (frozen)
- **Context:** Cancellation is rare (~6.56%) and costs are asymmetric (FN INR 120, FP INR 15, assignment assumption). Default 0.50 missed most cancellations.
- **Decision:** Select threshold by training-only OOF business-cost sweep and freeze **0.09** (`models/cancel_threshold.json`). API applies `flag = int(probability >= threshold)` using `predict_proba`.
- **Consequence:** Higher recall (0.6178) and lower test cost/1000 (INR 5474.50) than 0.50 (INR 7274.25), but low precision (0.1980) and more false positives (393). Probabilities remain uncalibrated scores; threshold is a policy knob, not a probability truth.

## Decision 3 - Local CPU, evidence-constrained RAG with guardrails
- **Context:** Support assistant must run locally (small CPU model) and avoid unsafe/hallucinated policy answers.
- **Decision:** Use local Qwen 2.5 0.5B Instruct on CPU with deterministic decoding; retrieve evidence with local TF-IDF/BM25/Chroma index; answer only from retrieved evidence (constrained extractive path where used); block/refuse via guardrails and similarity threshold (`models/rag_threshold.json`).
- **Consequence:** No external API dependency and better auditability. Trade-off: small-model quality limits, retrieval misses/wrong policy selection possible, and guardrails are limited (see risks).

## Decision 4 - Privacy-safe logging and no raw identifier persistence
- **Context:** Prediction logs are needed for monitoring but raw requests can contain identifiers/quasi-identifiers and sensitive text.
- **Decision:** Log one JSON object per monitored request with an explicit allow-list (`mlops/monitoring.py`): timestamp, model_version, endpoint, outcome, prediction, confidence, confidence_type, latency_ms, status_code, error_category. No raw request bodies, questions, answers, IDs, IP/user-agent, auth headers, tokens, or raw exceptions.
- **Consequence:** Lower privacy leakage risk and simpler compliance posture for this demo. Trade-off: reduced debugging detail; cannot reconstruct individual requests from logs.

## Decision 5 - Lightweight in-process monitoring and gated replacement
- **Context:** Assignment requires monitoring/drift awareness but no production platform.
- **Decision:** Use in-process counters/gauges/latency percentiles + JSONL logging (`app/main.py`, `mlops/monitoring.py`) and gate model replacement via `mlops/pipeline_gates.py` / drift checks / offline validation. No auto-retrain or auto-replace.
- **Consequence:** Simple and testable locally. Trade-off: process-local state is not durable/distributed; not production-scale observability.

## Risk register

| Risk | Severity | Existing mitigation | Residual risk | Recommended action |
|---|---|---|---|---|
| ETA errors on missing `distance_km` and city differences (Pune/missing-distance worse) | Medium | Segment metrics documented; missing values imputed by frozen pipeline; drift/gate checks | Missing-distance RMSE 13.79 vs overall 4.91; city RMSE varies | Show ETA ranges; flag missing-distance inputs; collect real distance data |
| Cancellation false positives / customer friction | High | Threshold selected by business cost; medium/high risk bands; no auto-cancel policy | Precision 0.198 at 0.09; 393 FP on test | Human review for high-risk actions; monitor FP complaints; recalibrate with real labels |
| Fairness disparity across cities (selection ratio 0.670 < 0.80) | High | Fairness report computed; no city-specific test tuning; documented limitation | Small positive counts; synthetic data; only city checked | Collect more data; review features for proxy bias; add more group audits before deployment |
| Training-serving input assumptions (`prep_time_min`, `rider_load`) | Medium | Assumptions documented in model cards/report; schema validation | Production availability/definitions may differ | Confirm upstream contracts; add feature availability checks and fallbacks |
| Data drift (distance/weather/promo etc.) | Medium | PSI/KS drift module and acceptance checks; monitoring logs | Drift can affect performance before labels arrive | Schedule drift runs; alert on PSI>0.2 and corroborating KPI drops |
| RAG retrieval misses / wrong policy selection | High | Evidence-constrained answering; similarity threshold; citations/sources | Golden eval still shows retrieval/selection failures possible | Add retrieval evals, better ranking, human review for policy-sensitive cases |
| Known OOS/scope acceptance and missed prompt-injection attacks | High | Keyword + few-shot classifier + output sanitization; fail-closed invalid JSON | 2 missed injection attacks in fixed suite; benign false positives from keywords | Expand adversarial tests; improve classifier data; keep human escalation |
| Limited harmful-content/output-masking heuristics | Medium | Supportive response path; output sanitization active in smoke path | Heuristics are not comprehensive PII/harm detection | Add dedicated safety filters and red-team tests before real use |
| Automated judge errors / same-model judge bias | Medium | Human review sample; limitations documented | Judge gave incorrect high score in observed disagreement (`gold_01`) | Use independent judge/human rubric and larger reviewed sample |
| Small synthetic evaluation datasets | Medium | Frozen splits and documented protocols; no test leakage in tuning | Metrics may not generalize to production | Validate on real data; expand test/golden sets |
| Container support-resource availability (model/index) | Medium | Lazy support loading; predictive endpoints independent; explicit unavailable refusal | `/support/ask` can be unavailable when resources missing | Package/index checks in deployment; health checks per dependency |
| Process-local monitoring / untested production scalability | Medium | Thread-safe in-process counters/logging; bounded memory | Not distributed/durable; no load testing | Externalize metrics/logs (Prometheus/ELK) and run load tests before prod |

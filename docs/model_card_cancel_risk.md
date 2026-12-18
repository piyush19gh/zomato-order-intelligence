# Model Card - Cancellation Risk Pipeline

## Model name and version
- Model: `cancel_pipeline` (frozen scikit-learn Pipeline; final Stage 2 production classifier: LogisticRegression, default settings, `A_logreg_default`).
- Saved artefact: `models/cancel_pipeline.joblib` (SHA-256 `ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab`).
- Threshold artefact: `models/cancel_threshold.json` (SHA-256 `76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27`), threshold `0.09`.
- Version identifier used by API: `cancel_pipeline-<sha256[:12]>` (derived from saved artefact bytes).
- Training data version (frozen split): `data/train.csv` SHA-256 `4492ba5574bcfd0f8540cc34d732dcbd7dcfe8293f82bfdc4157df09671a36f7`.

## Intended use
- Estimate order cancellation risk at order time and produce a binary action flag using frozen threshold `0.09` (`flag = int(cancel_probability >= 0.09)`).
- Intended for proactive support prioritization / confirmation outreach experiments (decision support), not automatic cancellation.
- Use only with the approved raw order-time features and frozen pipeline/preprocessing.

## Prohibited / inappropriate uses
- Do not automatically cancel orders or penalize customers/riders based solely on model output.
- Do not use leakage/post-outcome fields (`refund_issued`, `delivery_time_min`, `cancelled` as input).
- Do not use as a calibrated probability of real-world cancellation without calibration validation.
- Do not deploy to real users without fairness, privacy, and human-review controls beyond this synthetic project.
- Do not load the joblib artefact from untrusted sources (deserialization can execute arbitrary code).

## Training data and evaluation protocol
- Frozen Part A split: train 9,568 rows (626 cancelled, 6.5426%); test 2,392 rows (157 cancelled, 6.5635%).
- Task 12 compared candidates with training-only StratifiedKFold CV (5 folds, random_state=42) and PR-AUC (`average_precision_score`) as primary selection metric.
- Selected candidate: `A_logreg_default` (mean CV PR-AUC 0.265118; near-tie with class-weighted logistic but selected by pre-registered highest mean PR-AUC rule).
- Task 14 selected operating threshold on training OOF probabilities by business cost (`120*FN + 15*FP`, INR/1000), frozen at `0.09` before held-out test reporting.
- Held-out test used for reporting after threshold freeze; not for threshold optimization.

## Feature inputs and inference assumptions
- Raw input fields: `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `restaurant_id`.
- Feature engineering inside pipeline (`build_features` first): restaurant join, hour/peak/cyclical, frozen train `restaurant_freq` (unseen -> 0), `distance_x_rain`, `distance_band`.
- Preprocessing: median imputation + scaling for numeric; most-frequent + one-hot (`drop='first'`, `handle_unknown='ignore'`) for categoricals.
- Assumptions (explicit): `prep_time_min` and `rider_load` are treated as available order-time signals in this synthetic project; production requires verified order-time availability.
- Inference rule uses `predict_proba`; `predict()` default 0.5 is not the production decision rule.

## Overall performance (frozen test set, actual)
| Metric | Value |
|---|---:|
| PR-AUC (Average Precision) | 0.329525 |
| Threshold | 0.09 |
| Recall (positive/cancelled) | 0.617834 |
| Precision (positive/cancelled) | 0.197959 |
| F1 (positive/cancelled) | 0.299845 |
| TN / FP / FN / TP | 1842 / 393 / 60 / 97 |
| Business cost @0.09 | INR 13095.00 total; INR 5474.50 per 1000 |
| Business cost @0.50 (same model) | INR 17400.00 total; INR 7274.25 per 1000 |
| Cost reduction vs 0.50 | 24.741% (test reporting) |

## Segment-level performance (actual city fairness slice, test, threshold 0.09)
| City | n | actual cancellations | TN | FP | FN | TP | selection rate | TPR (recall) | FPR | precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 394 | 91 | 13 | 20 | 0.214286 | 0.606061 | 0.187629 | 0.180180 |
| Delhi | 450 | 25 | 362 | 63 | 11 | 14 | 0.171111 | 0.560000 | 0.148235 | 0.181818 |
| Hyderabad | 426 | 29 | 336 | 61 | 9 | 20 | 0.190141 | 0.689655 | 0.153652 | 0.246914 |
| Mumbai | 525 | 29 | 382 | 114 | 9 | 20 | 0.255238 | 0.689655 | 0.229839 | 0.149254 |
| Pune | 473 | 41 | 368 | 64 | 18 | 23 | 0.183932 | 0.560976 | 0.148148 | 0.264368 |

Fairness summary (test): demographic parity difference 0.084127 (Mumbai-Delhi); equal opportunity difference 0.129655 (max TPR cities Hyderabad/Mumbai 0.689655 minus Delhi 0.560000); selection ratio 0.670398 (<0.80 flag).

## Limitations and ethical considerations
- Class imbalance is severe (~6.56% positive). Recall is improved at 0.09 but precision is low (0.198), so many flagged orders are false positives.
- False positives impose customer-friction/contact cost; false negatives miss cancellations. Threshold reflects FN=120/FP=15 INR assumption, not all real-world costs.
- Probabilities are uncalibrated model scores; do not interpret as exact real-world probabilities.
- City fairness disparities exist (selection ratio below 0.80); small positive counts per city make rates unstable. Synthetic data limits external validity.
- City is only one fairness dimension; no demographic/person-level fairness claims are made.
- The XGBoost model used for SHAP explanations (Task 15) is explanation-only and not the production classifier.

## Why the neural challenger was not selected
- Task 12 selected `A_logreg_default` by pre-registered training-only CV PR-AUC criterion (best mean CV PR-AUC 0.265118). The MLP challenger (Part B Task 17/18 evidence) did not beat the selected logistic-regression operating point under the same frozen split/cost framing and added complexity/training variance.
- Production choice favored the simpler, auditable, reproducible logistic pipeline with frozen threshold and clear inference rule.

## Monitoring and human oversight
- Log only allow-listed prediction metadata (no raw payloads/IDs/PII); monitor latency, error rate, and rolling cancel-flag rate.
- Monitor drift (PSI/KS) and realized cancellation outcomes by segment/city when labels are available.
- Human review required before high-impact interventions; use risk bands (low/medium/high) for outreach intensity, never auto-cancel.
- Re-tune/retrain only via training-only evaluation and release gates; do not tune city-specific thresholds on test results.

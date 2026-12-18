# Model Card - ETA Prediction Pipeline

## Model name and version
- Model: `eta_pipeline` (frozen scikit-learn Pipeline; final Stage 1 model: Lasso regression).
- Saved artefact: `models/eta_pipeline.joblib` (SHA-256 `cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0`).
- Version identifier used by API: `eta_pipeline-<sha256[:12]>` (derived from saved artefact bytes at load time; deterministic).
- Training data version (frozen split): `data/train.csv` SHA-256 `4492ba5574bcfd0f8540cc34d732dcbd7dcfe8293f82bfdc4157df09671a36f7`.

## Intended use
- Predict delivery ETA (`delivery_time_min`, minutes) for a food order at order-time using approved raw inputs.
- Intended for internal decision support / customer ETA display experiments in this synthetic Zomato-style project.
- Decision support only; outputs should be presented with uncertainty/context, not as guarantees.

## Prohibited / inappropriate uses
- Do not use for real customer-facing dispatch promises without real-data validation, calibration, monitoring, and human operations review.
- Do not use on non-order-time features or post-outcome/leakage fields (`cancelled`, `refund_issued`, realized delivery outcomes).
- Do not use for high-stakes automated decisions (e.g., penalties, rider sanctions) without human review.
- Do not load the joblib artefact from untrusted sources (deserialization can execute arbitrary code).

## Training data and evaluation protocol
- Frozen Part A split: train 9,568 rows (`data/train.csv`), test 2,392 rows (`data/test.csv`); split held fixed.
- Baseline: training-set mean ETA predictor (`53.916607` minutes), baseline test RMSE `14.749624` minutes.
- Model selection/tuning used training-only validation/CV (80/20 split, random_state=42; 5-fold CV inside fitting partition as recorded in Part B). Held-out test used once for final evaluation.
- Final selected model: Lasso (`alpha=0.002154434690031882`) after Task 6 comparison/tuning; full train refit then one final test evaluation.

## Feature inputs and inference assumptions
- Raw API/input fields (order-time): `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `restaurant_id`.
- Pipeline performs feature engineering internally (`build_features` first step): restaurant join, hour/peak/cyclical time, `restaurant_freq` (frozen train frequency map; unseen ID -> 0), `distance_x_rain`, fixed-edge `distance_band`.
- Numeric/categorical engineered features follow `src/features.py` contract (15 numeric + 5 categorical). Missing numeric values are median-imputed; unknown categoricals handled by one-hot `handle_unknown="ignore"`.
- Assumptions (explicit): `prep_time_min` and `rider_load` are treated as order-time available dispatch/kitchen estimates in this synthetic project; production use requires equivalent order-time availability.

## Overall performance (frozen test set)
| Metric | Value |
|---|---:|
| Baseline test RMSE (train mean) | 14.749624 min |
| Test RMSE | 4.914220 min |
| Test MAE | 3.543929 min |
| Test R² | 0.888985 |
| RMSE improvement vs baseline | 66.68% (>=30% target met) |

## Segment-level performance (actual Part B evidence)
### City-level RMSE (test)
| City | n | RMSE (min) |
|---|---:|---:|
| Bengaluru | 518 | 4.684911 |
| Delhi | 450 | 4.668593 |
| Hyderabad | 426 | 4.928153 |
| Mumbai | 525 | 4.805508 |
| Pune | 473 | 5.463406 |

### Distance-band / missing-distance RMSE (test)
| Segment | n | RMSE (min) | Mean residual (min) |
|---|---:|---:|---:|
| short (`distance_km <= 2`) | 540 | 3.517349 | -0.086928 |
| medium (`2 < distance_km <= 5`) | 1075 | 3.954897 | 0.045945 |
| long (`distance_km > 5`) | 686 | 4.974406 | -0.021945 |
| distance missing (excluded from bands) | 91 | 13.786374 | -0.767847 |

Residuals are `actual - predicted`. Error spread is larger for non-short and especially missing-distance cases.

## Limitations and ethical considerations
- Synthetic data: distributions and relationships may not represent real Zomato operations.
- Missing `distance_km` rows (n=91) have materially worse RMSE; predictions for incomplete location inputs are less reliable.
- City performance differs (Pune highest RMSE); do not assume uniform quality across geographies.
- Point predictions have no calibrated prediction interval; use ranges/buffers for customer communication.
- Model can miss unobserved real-time factors (traffic incidents, rider reassignment, kitchen delays).
- No fairness-sensitive personal attributes used, but geographic/service disparities can still affect users; monitor segment error.

## Monitoring and human oversight
- Monitor request volume, latency (P50/P95/P99), and error rates via Task 4 monitoring/logging.
- Monitor input drift (Task 5 PSI/KS) and segment RMSE when labels become available.
- Require human/operations review before using ETA outputs for policy decisions affecting riders/customers.
- Retraining/replacement only through frozen gate + offline validation process; no automatic model replacement.

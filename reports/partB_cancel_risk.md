# Part B Stage 2 - Cancellation-risk classifier

## Task 9 - Framing and imbalance diagnostics

### Stage 2 objective

Predict whether an order will be cancelled at order time so operations can proactively confirm risky orders before a rider is dispatched. This stage uses the frozen Part A split (`data/train.csv`, `data/test.csv`) and treats Task 9 outputs as reporting-only diagnostics (no model selection/tuning).

### Problem framing

| Item | Definition |
| --- | --- |
| Target | `cancelled` (binary) |
| Positive class | `cancelled = 1` (order cancelled) |
| Negative class | `cancelled = 0` (order not cancelled) |
| Prediction point | Order time (pre-dispatch / pre-delivery) |
| False negative business cost | INR 120 (missed cancellation; wasted rider dispatch) |
| False positive business cost | INR 15 (unnecessary proactive confirmation call) |
| Primary model-selection metric (later Stage 2 tasks) | Precision-recall AUC (PR-AUC) |
| PR-AUC reporting convention | `average_precision_score (sklearn AP; no interpolation)` |

PR-AUC convention note: `average_precision_score(y_true, y_score)` is used consistently for probability/score-based PR-AUC reporting. For a no-skill classifier with constant positive-class scores, this equals the observed positive-class prevalence in the evaluated set.

### Dataset verification (frozen Part A split)

Verified on the existing split files (not regenerated/resplit/modified): train rows=9568, test rows=2392; target values are only 0/1; no missing target values; no train/test `order_id` overlap.

### Class distribution (actual calculated values)

| Split | Rows | Negative (0) | Positive (1) | Negative % | Positive % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 9568 | 8942 | 626 | 93.4574% | 6.5426% |
| Test | 2392 | 2235 | 157 | 93.4365% | 6.5635% |

The class distribution is imbalanced (about 6.54% cancelled in both splits), consistent with the frozen stratified Part A split.

### Dummy baseline (never-cancelled)

A `DummyClassifier(strategy='constant', constant=0)` was fit on training data only and evaluated on the frozen test set. Class predictions are constant 0; PR-AUC is evaluated using constant positive-class scores (0.0 for every test row) under the stated `average_precision_score` convention.

| Metric | Value |
| --- | ---: |
| Test accuracy (never-cancelled dummy) | 0.934365 (93.4365%) |
| Test positive-class recall | 0.000000 |
| No-skill PR-AUC (AP, constant positive scores) | 0.065635 |
| Test positive prevalence (reference) | 0.065635 |

Dummy confusion matrix (test set, rows=actual, cols=predicted; labels [0,1]):

|  | Pred 0 (not cancelled) | Pred 1 (cancelled) |
| --- | ---: | ---: |
| Actual 0 (not cancelled) | TN = 2235 | FP = 0 |
| Actual 1 (cancelled) | FN = 157 | TP = 0 |

The never-cancelled dummy is accurate because most orders are not cancelled, but it detects zero cancelled orders (positive-class recall 0.0), so it is useless for the business objective.

### Metric interpretation (Task 9)

Accuracy is a poor headline metric here because a never-cancelled classifier achieves 93.44% accuracy by predicting the majority class while missing every cancellation (recall 0.0), which is the costly failure mode. ROC-AUC can also be a weak primary business metric for rare-event prioritization because it summarizes ranking over both classes and can look optimistic when negatives dominate; PR-AUC is preferred because it focuses on precision-recall tradeoffs for the positive (cancelled) class that operations must act on.

The no-skill PR-AUC baseline is 0.065635 (equal to the test positive rate), so later models must beat this positive-class precision-recall baseline while being evaluated under the same frozen split and PR-AUC convention.

### Reproducibility

```powershell
.\.venv\Scripts\python.exe scripts\partB_cancel_baseline.py
.\.venv\Scripts\python.exe tests\test_cancel_baseline.py
```

Outputs above are diagnostics/reporting only. No test-set model selection was performed.

## Task 10 - Leakage audit with evidence

### What data leakage means

Data leakage occurs when model inputs contain information that would not be available at the prediction point, or that directly/indirectly encodes the target outcome. Leakage can produce unrealistically high offline metrics but fails in production because the leaked signal is unavailable or changes the decision context.

### Controlled demonstration methodology (reporting only)

To demonstrate leakage, one plain `LogisticRegression` (scikit-learn default settings; no tuning) was trained on the frozen training split only. The input set intentionally included two forbidden post-outcome columns (`refund_issued`, `delivery_time_min`) alongside the otherwise permitted Stage 1 engineered features. Preprocessing used the existing Stage 1 design: `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` with a frozen training-derived restaurant frequency dictionary, median numeric imputation, standard scaling, most-frequent categorical imputation, and `OneHotEncoder(drop='first', handle_unknown='ignore')`. All learned preprocessing was fit on training data only. The model was evaluated once on the frozen test set using positive-class predicted probabilities (`predict_proba`) and ROC-AUC.

| Demonstration setting | Value |
| --- | --- |
| Model | `LogisticRegression()` (default settings) |
| Split | Frozen Part A train/test (train fit only) |
| Intentionally leaky columns included | `refund_issued`, `delivery_time_min` |
| Categorical encoding | `OneHotEncoder(drop='first', handle_unknown='ignore')` |
| ROC-AUC input | Positive-class predicted probabilities (`predict_proba[:, 1]`) |
| Test ROC-AUC (leakage demonstration only) | 0.997800 |
| Convergence warnings observed | None |

This ROC-AUC is a leakage demonstration/reporting figure only. It is **not** used for model selection, tuning, threshold choice, or deployment. The leaky model is not saved as an artefact and will not be used again.

### Why the leaky result is unsuitable

`refund_issued` and `delivery_time_min` are post-order outcomes: refund status is known only after cancellation/failure handling, and realized delivery time is known only after delivery completes (or not at all for cancelled orders). Using them at order time would leak outcome information and overstate production performance.

### Generator evidence (synthetic data)

The synthetic generator (`data/generate_data.py`) explicitly constructs the refund field as leaky: `orders["refund_issued"] = np.where(orders.cancelled == 1, 1, rng.binomial(1, 0.01, N))` (commented as leaky on purpose). In the actual frozen data this creates a near-deterministic relationship: P(refund_issued=1 | cancelled=1) = 1.000000 (train) / 1.000000 (test), while P(refund_issued=1 | cancelled=0) = 0.011071 (train) / 0.011186 (test). Also P(cancelled=1 | refund_issued=1) = 0.863448 (train) / 0.862637 (test). `delivery_time_min` is also post-outcome/realized-duration information and is excluded for order-time cancellation prediction.

### Cancellation-specific leakage register (Task 10)

| Raw column | Status | Reason | Availability at order time |
| --- | --- | --- | --- |
| `order_id` | Excluded | Identifier; no stable predictive signal. | Known, but not a model feature. |
| `customer_id` | Excluded | Identifier; not used as a raw categorical feature. | Known, but not a model feature. |
| `restaurant_id` (raw) | Excluded as raw column (replaced) | Replaced by training-derived frequency encoding (`restaurant_freq`) to avoid high-cardinality memorisation. | Raw ID known; only derived frequency encoding is used. |
| `order_ts` (raw) | Excluded as raw column (replaced) | Replaced by derived time features (`hour`, `is_peak_hour`, `hour_sin`, `hour_cos`). | Timestamp known; only derived features are used. |
| `cancelled` | Excluded as input (target) | Classification target to predict. | Not known at prediction time. |
| `refund_issued` | Excluded (leakage) | Post-cancellation/post-outcome field; in synthetic generator it is set from cancellation outcome. | Not known at order time. |
| `delivery_time_min` | Excluded (leakage/post-outcome) | Realized delivery duration observed after dispatch/delivery; unavailable for pre-dispatch cancellation decision. | Not known at order time. |
| `is_value_outlier` | Excluded | Part A audit flag from training IQR rule; diagnostic artefact, not a stable production input. | Not a production-time input. |

Raw-column exclusions are distinct from legitimate derived features: `order_ts` -> hour/peak/cyclical features; `restaurant_id` -> `restaurant_freq` (frozen train-frequency map, unseen -> 0).

### `prep_time_min` and `rider_load` availability decisions

- `prep_time_min`: **Kept (with assumption)**. In this synthetic project it is available as an order-time preparation estimate used by the ETA flow; Stage 1 kept it as known when ETA is shown. It is usable only if an equivalent preparation-time estimate is available at prediction time in production. This is an explicit project assumption, not a verified real-world fact.
- `rider_load`: **Kept (with assumption)**. Stage 1 treated current rider workload as dispatch-system information available when the estimate is produced. We assume current rider workload/dispatch load is available from dispatch at order time. This is an explicit project assumption, not a verified real-world fact.
- Generator inspection note: `prep_time_min` and `rider_load` are generated before `cancelled` in `data/generate_data.py` (no post-outcome assignment from cancellation), and Stage 1 already documented them as available-at-estimate-time inputs; no material contradiction requiring a feature-set change was found.

### Final permitted feature set for Tasks 11-16 (leak-free)

The Stage 2 cancellation models (Tasks 11-16) must use the existing `src/features.py` contract and permitted features only:

- First pipeline step: `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` (frozen train-derived dictionary; unseen restaurant IDs map to 0).
- Numeric features: `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`, `hour`, `is_peak_hour`, `hour_sin`, `hour_cos`, `restaurant_freq`, `distance_x_rain`, `rating`, `avg_prep_min`, `price_tier`.
- Categorical features: `city`, `weather`, `payment_mode`, `cuisine`, `distance_band`.
- Preprocessing: median numeric imputation + scaling where required; most-frequent categorical imputation; `OneHotEncoder(drop='first', handle_unknown='ignore')` for logistic regression; full one-hot for future tree models. Fit on training data only.
- Forbidden inputs: `refund_issued`, `delivery_time_min`, `cancelled` (target), raw IDs/timestamp/audit flags except allowed derived features.

No leaky model is saved or reused. Task 11 will fit the leak-free Logistic Regression separately.

### Reproducibility (Task 10)

```powershell
.\.venv\Scripts\python.exe scripts\partB_cancel_leakage_audit.py
.\.venv\Scripts\python.exe tests\test_cancel_leakage_audit.py
```

## Task 11 - Logistic regression (leak-free)

### Model configurations

Two leak-free logistic-regression pipelines were fitted independently on the full training set (no test-set model selection/tuning):

| Model | Estimator configuration |
| --- | --- |
| A. Default logistic regression | `LogisticRegression()` (all other settings default) |
| B. Class-weighted logistic regression | `LogisticRegression(class_weight='balanced')` (all other settings default) |

### Leak-free pipeline / protocol

- Frozen Part A split used as-is (`data/train.csv` 9568 rows, `data/test.csv` 2392 rows). No regeneration/resplit/imputation of source files.
- First step: `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` with `freq_counts` computed from training data only (`restaurant_id.value_counts().to_dict()`; unseen IDs map to 0).
- Preprocessing (existing `src/features.py` design, fit on training only): median numeric imputation + `StandardScaler`; most-frequent categorical imputation + `OneHotEncoder(drop='first', handle_unknown='ignore')`.
- Permitted features only (20): numeric `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`, `hour`, `is_peak_hour`, `hour_sin`, `hour_cos`, `restaurant_freq`, `distance_x_rain`, `rating`, `avg_prep_min`, `price_tier`; categorical `city`, `weather`, `payment_mode`, `cuisine`, `distance_band`. Forbidden/leaky columns (`refund_issued`, `delivery_time_min`, `cancelled` target, raw IDs/timestamps/audit flags) excluded from transformed matrices.
- Threshold for reported class predictions/confusion matrices: default `0.5`. Probability metrics (PR-AUC/ROC-AUC) use positive-class probabilities, not thresholded labels.
- Test-set metrics are reporting-only diagnostics for this task; final model selection belongs to Task 12 (training-only CV).

### Balanced class weights (from training data)

Formula: `weight_c = n_samples / (n_classes * n_c)`

- `n_samples=9568`, `n_classes=2`
- Class 0 (not cancelled): count=8942, weight=0.535003
- Class 1 (cancelled): count=626, weight=7.642173
- Positive/negative weight ratio: 14.284345 (cancelled orders are weighted 14.28x more than non-cancelled orders).

### Test-set metrics (reporting only; threshold=0.5)

| Model | TN | FP | FN | TP | Precision (pos) | Recall (pos) | F1 (pos) | Accuracy | PR-AUC (AP) | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression(default) | 2227 | 8 | 144 | 13 | 0.619048 | 0.082803 | 0.146067 | 0.936455 | 0.329525 | 0.804714 |
| LogisticRegression(class_weight='balanced') | 1654 | 581 | 42 | 115 | 0.165230 | 0.732484 | 0.269637 | 0.739548 | 0.321898 | 0.807501 |

Confusion matrices (rows=actual, cols=predicted; labels [0,1]):

**LogisticRegression(default)**

|  | Pred 0 | Pred 1 |
| --- | ---: | ---: |
| Actual 0 | TN=2227 | FP=8 |
| Actual 1 | FN=144 | TP=13 |

**LogisticRegression(class_weight='balanced')**

|  | Pred 0 | Pred 1 |
| --- | ---: | ---: |
| Actual 0 | TN=1654 | FP=581 |
| Actual 1 | FN=42 | TP=115 |

### Manual metric verification (from confusion-matrix cells)

Manual formulas (zero-denominator => 0, consistent with `zero_division=0`): `precision=TP/(TP+FP)`, `recall=TP/(TP+FN)`, `F1=2*precision*recall/(precision+recall)`.

| Model | Manual precision | sklearn precision | Manual recall | sklearn recall | Manual F1 | sklearn F1 | |manual-sklearn| <= 1e-12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LogisticRegression(default) | 0.619048 | 0.619048 | 0.082803 | 0.082803 | 0.146067 | 0.146067 | PASS |
| LogisticRegression(class_weight='balanced') | 0.165230 | 0.165230 | 0.732484 | 0.732484 | 0.269637 | 0.269637 | PASS |

Printed assertion result (both models): PASS (precision/recall/F1 manual values match sklearn within abs tolerance 1e-12).

### Five-order probability/class comparison (first 5 test rows, same rows for both models)

| order_id | Actual cancelled | Default P(cancelled=1) | Default pred (thr=0.5) | Weighted P(cancelled=1) | Weighted pred (thr=0.5) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100005 | 0 | 0.054064 | 0 | 0.428466 | 0 |
| 100006 | 0 | 0.008707 | 0 | 0.111503 | 0 |
| 100008 | 0 | 0.106353 | 0 | 0.610179 | 1 |
| 100014 | 0 | 0.013930 | 0 | 0.149999 | 0 |
| 100017 | 0 | 0.020040 | 0 | 0.218571 | 0 |

Probability vs class prediction: the model outputs `P(cancelled=1)` (a score between 0 and 1). A binary class prediction applies a decision threshold (here 0.5): predict cancelled when probability >= 0.5, else not cancelled. The same probability can produce different class decisions under different thresholds; class weighting changes the fitted model and therefore its probabilities, not just the threshold.

### Interpretation (observed test results; reporting only)

- Class weighting improves positive-class recall (0.082803 -> 0.732484), meaning more actual cancellations are flagged.
- Precision decreases (0.619048 -> 0.165230) and false positives increase (8 -> 581), the expected trade-off when the model is pushed to flag more positives.
- F1 changes from 0.146067 to 0.269637; PR-AUC (threshold-free) is 0.329525 (default) vs 0.321898 (weighted), ROC-AUC 0.804714 vs 0.807501.
- These test metrics must not determine final model selection. Task 12 will compare candidates using training-only stratified cross-validation and the pre-registered PR-AUC criterion; the test set remains for later reporting.
- Probabilities are model scores, not calibrated real-world cancellation probabilities (no calibration evidence).
- Convergence warnings: none observed.

### Reproducibility (Task 11)

```powershell
.\.venv\Scripts\python.exe scripts\partB_cancel_logistic.py
.\.venv\Scripts\python.exe tests\test_cancel_logistic.py
```

## Task 12 - Resampling inside the validation loop

### Protocol (training data only)

- Data: `data/train.csv` only (9568 rows; cancelled=626, not-cancelled=8942). `data/test.csv` was **not** used for Task 12 model fitting, scoring, or selection.
- CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`; the same 5 fold-index pairs were materialized once and reused for all 5 approaches.
- Leakage controls: `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` with frozen train frequency dictionary; all preprocessing/encoding/imputation/scaling fit inside each fitting fold only; forbidden columns (`refund_issued`, `delivery_time_min`, `cancelled` target, raw IDs/timestamps/audit flags) excluded by feature contract.
- Scoring: positive-class probabilities for PR-AUC (`average_precision_score`) and ROC-AUC; threshold 0.5 for precision/recall/F1 (`zero_division=0`). PR-AUC fold std uses `ddof=0` (documented).
- No hyperparameter tuning, no threshold tuning, no early stopping, no test-set selection.

### Five compared approaches

| Approach | Model/config | Encoding | Sampler / imbalance handling |
| --- | --- | --- | --- |
| A. LogisticRegression (default) | `LogisticRegression()` | drop='first' | none |
| B. LogisticRegression (class_weight='balanced') | `LogisticRegression(class_weight='balanced')` | drop='first' | none |
| C. LogisticRegression + SMOTE (imblearn Pipeline, training folds only) | `LogisticRegression()` | drop='first' | SMOTE(sampling_strategy='auto', random_state=42, k_neighbors=5) |
| D. RandomForestClassifier (class_weight='balanced') | `RandomForestClassifier(n_estimators=200, class_weight='balanced', min_samples_leaf=10, random_state=42, n_jobs=-1)` | full one-hot | none |
| E. XGBClassifier (scale_pos_weight from fitting fold) | `XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, objective='binary:logistic', eval_metric='logloss', tree_method='hist', random_state=42, n_jobs=1) + fold-specific scale_pos_weight` | full one-hot | none |

SMOTE pipeline structure (C only): `ImbPipeline([('features', FunctionTransformer(build_features,...)), ('preprocess', fitted train-fold preprocessor), ('sampler', SMOTE(sampling_strategy='auto', random_state=42, k_neighbors=5)), ('model', LogisticRegression())])`. SMOTE is inside `imblearn.pipeline.Pipeline` (not sklearn Pipeline) and is fit/resampled only on each CV fitting fold; validation folds are never resampled.

XGBoost `scale_pos_weight` was computed per fitting fold as `(neg/pos)` from fitting labels only (not validation labels): fold 1=14.277445 (7153/501), fold 2=14.277445 (7153/501), fold 3=14.308000 (7154/500), fold 4=14.279441 (7154/501), fold 5=14.279441 (7154/501).

### SMOTE training-fold-only evidence (actual counts)

| Fold | Fit neg before | Fit pos before | Fit total before | Fit neg after SMOTE | Fit pos after SMOTE | Fit total after | Val neg (unchanged) | Val pos (unchanged) | Val total (unchanged) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7153 | 501 | 7654 | 7153 | 7153 | 14306 | 1789 | 125 | 1914 |
| 2 | 7153 | 501 | 7654 | 7153 | 7153 | 14306 | 1789 | 125 | 1914 |
| 3 | 7154 | 500 | 7654 | 7154 | 7154 | 14308 | 1788 | 126 | 1914 |
| 4 | 7154 | 501 | 7655 | 7154 | 7154 | 14308 | 1788 | 125 | 1913 |
| 5 | 7154 | 501 | 7655 | 7154 | 7154 | 14308 | 1788 | 125 | 1913 |

Evidence: minority class increased in every fitting fold; validation counts unchanged; SMOTE fit_resample applied only to fitting-fold data (diagnostic reproduced per fold). SMOTE interpolation on one-hot encoded categoricals can create fractional synthetic category values (documented limitation).

### Fold-level results (25 model-fold evaluations)

| Approach | Fold | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. LogisticRegression (default) | 1 | 0.700000 | 0.056000 | 0.103704 | 0.285352 | 0.756955 |
| B. LogisticRegression (class_weight='balanced') | 1 | 0.143860 | 0.656000 | 0.235971 | 0.285209 | 0.758971 |
| C. LogisticRegression + SMOTE (imblearn Pipeline, training folds only) | 1 | 0.144128 | 0.648000 | 0.235808 | 0.271113 | 0.755564 |
| D. RandomForestClassifier (class_weight='balanced') | 1 | 0.192771 | 0.512000 | 0.280088 | 0.237622 | 0.765031 |
| E. XGBClassifier (scale_pos_weight from fitting fold) | 1 | 0.173034 | 0.616000 | 0.270175 | 0.259435 | 0.763819 |
| A. LogisticRegression (default) | 2 | 0.444444 | 0.032000 | 0.059701 | 0.241665 | 0.774345 |
| B. LogisticRegression (class_weight='balanced') | 2 | 0.150177 | 0.680000 | 0.246020 | 0.233276 | 0.772776 |
| C. LogisticRegression + SMOTE (imblearn Pipeline, training folds only) | 2 | 0.149565 | 0.688000 | 0.245714 | 0.239174 | 0.772016 |
| D. RandomForestClassifier (class_weight='balanced') | 2 | 0.217391 | 0.520000 | 0.306604 | 0.260459 | 0.766041 |
| E. XGBClassifier (scale_pos_weight from fitting fold) | 2 | 0.176334 | 0.608000 | 0.273381 | 0.276847 | 0.775633 |
| A. LogisticRegression (default) | 3 | 0.600000 | 0.047619 | 0.088235 | 0.299564 | 0.786478 |
| B. LogisticRegression (class_weight='balanced') | 3 | 0.163004 | 0.706349 | 0.264881 | 0.297867 | 0.784844 |
| C. LogisticRegression + SMOTE (imblearn Pipeline, training folds only) | 3 | 0.161111 | 0.690476 | 0.261261 | 0.287323 | 0.773525 |
| D. RandomForestClassifier (class_weight='balanced') | 3 | 0.194767 | 0.531746 | 0.285106 | 0.240366 | 0.765580 |
| E. XGBClassifier (scale_pos_weight from fitting fold) | 3 | 0.172840 | 0.555556 | 0.263653 | 0.253588 | 0.748043 |
| A. LogisticRegression (default) | 4 | 0.625000 | 0.040000 | 0.075188 | 0.287874 | 0.816635 |
| B. LogisticRegression (class_weight='balanced') | 4 | 0.161404 | 0.736000 | 0.264748 | 0.271879 | 0.811002 |
| C. LogisticRegression + SMOTE (imblearn Pipeline, training folds only) | 4 | 0.165468 | 0.736000 | 0.270191 | 0.256579 | 0.804604 |
| D. RandomForestClassifier (class_weight='balanced') | 4 | 0.201987 | 0.488000 | 0.285714 | 0.241799 | 0.772957 |
| E. XGBClassifier (scale_pos_weight from fitting fold) | 4 | 0.167939 | 0.528000 | 0.254826 | 0.258887 | 0.771763 |
| A. LogisticRegression (default) | 5 | 0.333333 | 0.064000 | 0.107383 | 0.211137 | 0.774658 |
| B. LogisticRegression (class_weight='balanced') | 5 | 0.148673 | 0.672000 | 0.243478 | 0.204876 | 0.774519 |
| C. LogisticRegression + SMOTE (imblearn Pipeline, training folds only) | 5 | 0.148479 | 0.664000 | 0.242690 | 0.205317 | 0.774537 |
| D. RandomForestClassifier (class_weight='balanced') | 5 | 0.214286 | 0.504000 | 0.300716 | 0.202249 | 0.757485 |
| E. XGBClassifier (scale_pos_weight from fitting fold) | 5 | 0.171021 | 0.576000 | 0.263736 | 0.190853 | 0.749991 |

### Comparison summary (mean over 5 folds; PR-AUC std ddof=0)

| Approach | Mean CV precision | Mean CV recall | Mean CV F1 | Mean CV PR-AUC | PR-AUC fold std (ddof=0) | Mean CV ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. LogisticRegression (default) | 0.540556 | 0.047924 | 0.086842 | 0.265118 | 0.033400 | 0.781814 |
| B. LogisticRegression (class_weight='balanced') | 0.153423 | 0.690070 | 0.251020 | 0.258622 | 0.034507 | 0.780423 |
| C. LogisticRegression + SMOTE (imblearn Pipeline, training folds only) | 0.153750 | 0.685295 | 0.251133 | 0.251901 | 0.028206 | 0.776049 |
| D. RandomForestClassifier (class_weight='balanced') | 0.204240 | 0.511149 | 0.291646 | 0.236499 | 0.018929 | 0.765419 |
| E. XGBClassifier (scale_pos_weight from fitting fold) | 0.172234 | 0.576711 | 0.265155 | 0.247922 | 0.029592 | 0.761850 |

### Selection (Task 12)

- Winner (highest unrounded mean CV PR-AUC): **A. LogisticRegression (default)** (mean PR-AUC=0.265118297854, std=0.033399872658).
- Runner-up: **B. LogisticRegression (class_weight='balanced')** (mean PR-AUC=0.258621506782, std=0.034507406601).
- Absolute mean difference (winner-runner-up): 0.006496791072.
- Near-tie: YES (difference < winner fold std PR-AUC reference = 0.033399872658; convention stated). Runner-up std also shown: 0.034507406601. Selection still follows pre-registered criterion (highest mean CV PR-AUC); no statistical-significance claim.
- Selection used training-only CV PR-AUC; test set was not used.

### Handoff for Task 14

- Selected approach key: `A_logreg_default` (A. LogisticRegression (default)).
- Reusable builders in `scripts/partB_cancel_comparison.py`: `make_cv()`, `materialize_folds()`, `build_pipeline()`, `run_comparison()` (can be reused for Task 14 out-of-fold probability generation / final fit).
- Machine-readable summary: `experiments/task12_cv_comparison.json` (approach configs, fold indices/counts, SMOTE evidence, fold results, summary, winner).
- No final cancellation pipeline/threshold artefact created in Task 12.

### Reproducibility (Task 12)

```powershell
.\.venv\Scripts\python.exe scripts\partB_cancel_comparison.py
.\.venv\Scripts\python.exe tests\test_cancel_comparison.py
```

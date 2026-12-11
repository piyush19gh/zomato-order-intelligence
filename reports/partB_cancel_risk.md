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

## Task 13 - Interpretable tree and pruning

### Setup

- Frozen Part A split used (`data/train.csv` 9568, `data/test.csv` 2392); target `cancelled` (positive=1). Leak-free 20-feature contract preserved; `refund_issued`/`delivery_time_min`/target/raw IDs-timestamp-audit excluded from transformed inputs.
- Pipeline: `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` (train-derived frozen frequency dict) -> tree preprocessing (median impute + scale numeric, most-frequent impute + full one-hot `drop=None`, `handle_unknown='ignore'`) -> `DecisionTreeClassifier` (Gini). Preprocessing fitted on fitting data only for CV; refits on full train for final reported trees.
- Pruning selection used only training data via the same 5 stratified CV folds as Task 12 (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), verified against `experiments/task12_cv_comparison.json`. Test set used only for final reporting after configuration fixed.

### Unrestricted tree (before pruning)

| Setting | Value |
| --- | --- |
| Model | `DecisionTreeClassifier(criterion='gini', max_depth=None, min_samples_leaf=1, random_state=42)` |
| Class weighting / resampling | None |
| Actual depth | 22 |
| Node count | 1493 |
| Leaf count | 747 |
| Training PR-AUC | 1.000000 |
| Test PR-AUC | 0.081217 |

### Pruning grid CV (training-only, Task 12 folds)

| max_depth | min_samples_leaf | Mean CV PR-AUC | PR-AUC std (ddof=0) |
| ---: | ---: | ---: | ---: |
| 2 | 10 | 0.114013 | 0.012892 |
| 2 | 25 | 0.114013 | 0.012892 |
| 2 | 50 | 0.114013 | 0.012892 |
| 3 | 10 | 0.139762 | 0.012870 |
| 3 | 25 | 0.141932 | 0.014110 |
| 3 | 50 | 0.144836 | 0.010900 |
| 4 | 10 | 0.154247 | 0.008484 |
| 4 | 25 | 0.167857 | 0.015708 |
| 4 | 50 | 0.163904 | 0.010476 |

Selected pruned config (highest unrounded mean CV PR-AUC; tie-break smaller max_depth then larger min_samples_leaf): `max_depth=4`, `min_samples_leaf=25` (mean CV PR-AUC=0.167857).

### Pruned vs unrestricted comparison (test reported after selection)

| Model | max_depth (config) | min_samples_leaf | Actual depth | Nodes | Leaves | Training PR-AUC | Test PR-AUC | Train-test gap (train-test) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted DT | None | 1 | 22 | 1493 | 747 | 1.000000 | 0.081217 | 0.918783 |
| Pruned DT (selected) | 4 | 25 | 4 | 29 | 15 | 0.213571 | 0.210186 | 0.003386 |

Train-test PR-AUC gap change (pruned - unrestricted): -0.915397 (absolute gap reduction 0.915397).
Pruning reduced the train-test gap (less overfitting). Test PR-AUC improved (0.081217 -> 0.210186). The pruned configuration was fixed by CV before test evaluation; test results did not change the selected tree.

### Manual root Gini impurity (original training class counts)

Training class counts (verified): negative=8942, positive=626, total=9568.

Formula: `gini = 1 - sum(p_i^2) = 1 - (p_neg^2 + p_pos^2)`

- `p_neg = 8942/9568 = 0.934573578595`
- `p_pos = 626/9568 = 0.065426421405`
- Manual Gini = 0.122291609574

| Tree | Root samples | Manual Gini | sklearn root impurity (`tree_.impurity[0]`) | Absolute difference | <= 1e-9 |
| --- | ---: | ---: | ---: | ---: | --- |
| Unrestricted | 9568 | 0.122291609574 | 0.122291609574 | 1.110223024625e-16 | PASS |
| Pruned | 9568 | 0.122291609574 | 0.122291609574 | 1.110223024625e-16 | PASS |

Printed assertion result (both trees): PASS (|manual-library| <= 1e-9). Both root nodes cover all 9568 original training observations.

### Pruned tree rules (complete; depth <= 4)

```text
|--- num__distance_km <= 1.517166
|   |--- cat__payment_mode_cod <= 0.500000
|   |   |--- num__order_value_inr <= 0.020822
|   |   |   |--- num__rider_load <= 0.361186
|   |   |   |   |--- weights: [3617.000000, 61.000000] class: 0
|   |   |   |--- num__rider_load >  0.361186
|   |   |   |   |--- weights: [1564.000000, 82.000000] class: 0
|   |   |--- num__order_value_inr >  0.020822
|   |   |   |--- num__rider_load <= 1.072554
|   |   |   |   |--- weights: [1423.000000, 92.000000] class: 0
|   |   |   |--- num__rider_load >  1.072554
|   |   |   |   |--- weights: [220.000000, 44.000000] class: 0
|   |--- cat__payment_mode_cod >  0.500000
|   |   |--- num__rider_load <= 1.783922
|   |   |   |--- num__order_value_inr <= 0.049068
|   |   |   |   |--- weights: [1181.000000, 102.000000] class: 0
|   |   |   |--- num__order_value_inr >  0.049068
|   |   |   |   |--- weights: [232.000000, 64.000000] class: 0
|   |   |--- num__rider_load >  1.783922
|   |   |   |--- num__order_value_inr <= -0.069270
|   |   |   |   |--- weights: [38.000000, 15.000000] class: 0
|   |   |   |--- num__order_value_inr >  -0.069270
|   |   |   |   |--- weights: [17.000000, 22.000000] class: 1
|--- num__distance_km >  1.517166
|   |--- num__rider_load <= 0.361186
|   |   |--- cat__payment_mode_cod <= 0.500000
|   |   |   |--- num__order_value_inr <= -0.001332
|   |   |   |   |--- weights: [285.000000, 22.000000] class: 0
|   |   |   |--- num__order_value_inr >  -0.001332
|   |   |   |   |--- weights: [104.000000, 23.000000] class: 0
|   |   |--- cat__payment_mode_cod >  0.500000
|   |   |   |--- num__order_value_inr <= -0.159177
|   |   |   |   |--- weights: [41.000000, 6.000000] class: 0
|   |   |   |--- num__order_value_inr >  -0.159177
|   |   |   |   |--- weights: [34.000000, 18.000000] class: 0
|   |--- num__rider_load >  0.361186
|   |   |--- num__order_value_inr <= -0.268283
|   |   |   |--- weights: [34.000000, 2.000000] class: 0
|   |   |--- num__order_value_inr >  -0.268283
|   |   |   |--- cat__cuisine_Pizza <= 0.500000
|   |   |   |   |--- weights: [133.000000, 54.000000] class: 0
|   |   |   |--- cat__cuisine_Pizza >  0.500000
|   |   |   |   |--- weights: [19.000000, 19.000000] class: 0
```

### Business interpretation (root path example)

Root split uses transformed feature `num__distance_km` (scaled). Threshold 1.517166 in scaled units corresponds approximately to original `distance_km` = 8.265 (using train-fit scaler mean=4.151345, scale=2.711408); this is an approximate original-unit translation, not a raw-data split.

Example root-to-leaf path (actual exported path): `num__distance_km <= 1.517166` -> `cat__payment_mode_cod <= 0.500000` -> `num__order_value_inr <= 0.020822` -> `num__rider_load <= 0.361186` -> `leaf: class=not-cancelled (samples=3678, value=[0, 0])`

Business reading: the tree first separates orders by the root condition above; orders satisfying the left-branch conditions follow the shown path to a leaf whose class is the majority class in that training leaf. This gives an auditable rule, but it is a coarse surrogate for the probability model and should be used for explanation/triage rather than as a calibrated risk score.

### Notes

- Task 12 selected classifier remains unchanged: `A_logreg_default` (see `experiments/task12_cv_comparison.json`); this decision tree is an interpretable baseline/comparison only.
- No decision tree was saved as the official cancellation model; no threshold tuning/SHAP performed here.

### Reproducibility (Task 13)

```powershell
.\.venv\Scripts\python.exe scripts\partB_cancel_decision_tree.py
.\.venv\Scripts\python.exe tests\test_cancel_decision_tree.py
```

## Task 14 - Threshold tuning by business cost

### Setup

- Selected classifier (Task 12, unchanged): `A_logreg_default` = `LogisticRegression()` (default params/class_weight=None), mean CV PR-AUC=0.265118297854. No hyperparameter/feature/class-weight/preprocessing changes.
- Pipeline reused via Task 12 builders: `FunctionTransformer(build_features, kw_args={'freq_counts': frozen train freq})` -> median+scale numeric / most-frequent+one-hot(`drop='first'`, `handle_unknown='ignore'`) -> `LogisticRegression()`. Forbidden cols excluded from transformed inputs.
- Threshold selection used training data only (`data/train.csv`, 9568 rows). Test set was untouched until threshold was frozen and saved.

### OOF probability generation (train only)

- Reused exact 5 stratified CV folds from Task 12 (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), verified against `experiments/task12_cv_comparison.json` (indices/counts match).
- Per fold: fresh pipeline fitted on fitting partition only (preprocessing learned inside fold); positive-class probabilities predicted on validation partition; stored at original training-row positions.
- Coverage checks: exactly 9568 OOF probabilities; every row received exactly one prediction; no NaN/inf; all in [0,1]; no fit/val overlap (Task 12 fold validation).

| Fold | fit n | val n | val pos | val neg | fold PR-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7654 | 1914 | 125 | 1789 | 0.285352 |
| 2 | 7654 | 1914 | 125 | 1789 | 0.241665 |
| 3 | 7654 | 1914 | 126 | 1788 | 0.299564 |
| 4 | 7655 | 1913 | 125 | 1788 | 0.287874 |
| 5 | 7655 | 1913 | 125 | 1788 | 0.211137 |

Mean fold PR-AUC: 0.265118 (Task 12 reference 0.265118297854; abs diff 0.000000, within tolerance). Pooled OOF PR-AUC: 0.251832 (distinct metric; not required to equal mean fold PR-AUC).

### Business-cost threshold sweep (pooled training OOF)

Cost formula (assignment): `total_cost = 120 * FN + 15 * FP` (INR). Normalized: `cost_per_1000 = total_cost / n_orders * 1000`.

Grid: 0.05 to 0.95 step 0.01 (91 thresholds, integer-hundredths generation). Decision rule: `prediction = (probability >= threshold)`. Metrics use `zero_division=0` where applicable.

| threshold | TN | FP | FN | TP | precision | recall | f1 | total_cost_inr | cost_per_1000_inr |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 5708 | 3234 | 142 | 484 | 0.130178 | 0.773163 | 0.222836 | 65550.000000 | 6850.961538 |
| 0.06 | 6278 | 2664 | 175 | 451 | 0.144783 | 0.720447 | 0.241112 | 60960.000000 | 6371.237458 |
| 0.07 | 6736 | 2206 | 201 | 425 | 0.161536 | 0.678914 | 0.260976 | 57210.000000 | 5979.306020 |
| 0.08 | 7082 | 1860 | 227 | 399 | 0.176627 | 0.637380 | 0.276603 | 55140.000000 | 5762.959866 |
| 0.09 | 7337 | 1605 | 251 | 375 | 0.189394 | 0.599042 | 0.287797 | 54195.000000 | 5664.193144 |
| 0.10 | 7558 | 1384 | 285 | 341 | 0.197681 | 0.544728 | 0.290089 | 54960.000000 | 5744.147157 |
| 0.11 | 7746 | 1196 | 310 | 316 | 0.208995 | 0.504792 | 0.295603 | 55140.000000 | 5762.959866 |
| 0.12 | 7905 | 1037 | 325 | 301 | 0.224963 | 0.480831 | 0.306517 | 54555.000000 | 5701.818562 |
| 0.13 | 8013 | 929 | 338 | 288 | 0.236647 | 0.460064 | 0.312534 | 54495.000000 | 5695.547659 |
| 0.14 | 8130 | 812 | 352 | 274 | 0.252302 | 0.437700 | 0.320093 | 54420.000000 | 5687.709030 |
| 0.15 | 8216 | 726 | 368 | 258 | 0.262195 | 0.412141 | 0.320497 | 55050.000000 | 5753.553512 |
| 0.16 | 8291 | 651 | 390 | 236 | 0.266065 | 0.376997 | 0.311963 | 56565.000000 | 5911.893813 |
| 0.17 | 8364 | 578 | 406 | 220 | 0.275689 | 0.351438 | 0.308989 | 57390.000000 | 5998.118729 |
| 0.18 | 8426 | 516 | 422 | 204 | 0.283333 | 0.325879 | 0.303120 | 58380.000000 | 6101.588629 |
| 0.19 | 8476 | 466 | 435 | 191 | 0.290715 | 0.305112 | 0.297740 | 59190.000000 | 6186.245819 |
| 0.20 | 8525 | 417 | 443 | 183 | 0.305000 | 0.292332 | 0.298532 | 59415.000000 | 6209.761706 |
| 0.21 | 8573 | 369 | 454 | 172 | 0.317930 | 0.274760 | 0.294773 | 60015.000000 | 6272.470736 |
| 0.22 | 8609 | 333 | 460 | 166 | 0.332665 | 0.265176 | 0.295111 | 60195.000000 | 6291.283445 |
| 0.23 | 8635 | 307 | 466 | 160 | 0.342612 | 0.255591 | 0.292772 | 60525.000000 | 6325.773411 |
| 0.24 | 8665 | 277 | 475 | 151 | 0.352804 | 0.241214 | 0.286528 | 61155.000000 | 6391.617893 |
| 0.25 | 8686 | 256 | 482 | 144 | 0.360000 | 0.230032 | 0.280702 | 61680.000000 | 6446.488294 |
| 0.26 | 8718 | 224 | 488 | 138 | 0.381215 | 0.220447 | 0.279352 | 61920.000000 | 6471.571906 |
| 0.27 | 8732 | 210 | 500 | 126 | 0.375000 | 0.201278 | 0.261954 | 63150.000000 | 6600.125418 |
| 0.28 | 8762 | 180 | 505 | 121 | 0.401993 | 0.193291 | 0.261057 | 63300.000000 | 6615.802676 |
| 0.29 | 8779 | 163 | 514 | 112 | 0.407273 | 0.178914 | 0.248613 | 64125.000000 | 6702.027592 |
| 0.30 | 8794 | 148 | 520 | 106 | 0.417323 | 0.169329 | 0.240909 | 64620.000000 | 6753.762542 |
| 0.31 | 8809 | 133 | 524 | 102 | 0.434043 | 0.162939 | 0.236934 | 64875.000000 | 6780.413880 |
| 0.32 | 8826 | 116 | 530 | 96 | 0.452830 | 0.153355 | 0.229117 | 65340.000000 | 6829.013378 |
| 0.33 | 8831 | 111 | 531 | 95 | 0.461165 | 0.151757 | 0.228365 | 65385.000000 | 6833.716555 |
| 0.34 | 8840 | 102 | 534 | 92 | 0.474227 | 0.146965 | 0.224390 | 65610.000000 | 6857.232441 |
| 0.35 | 8849 | 93 | 538 | 88 | 0.486188 | 0.140575 | 0.218092 | 65955.000000 | 6893.290134 |
| 0.36 | 8856 | 86 | 541 | 85 | 0.497076 | 0.135783 | 0.213300 | 66210.000000 | 6919.941472 |
| 0.37 | 8863 | 79 | 545 | 81 | 0.506250 | 0.129393 | 0.206107 | 66585.000000 | 6959.134615 |
| 0.38 | 8870 | 72 | 547 | 79 | 0.523179 | 0.126198 | 0.203346 | 66720.000000 | 6973.244147 |
| 0.39 | 8873 | 69 | 558 | 68 | 0.496350 | 0.108626 | 0.178244 | 67995.000000 | 7106.500836 |
| 0.40 | 8876 | 66 | 564 | 62 | 0.484375 | 0.099042 | 0.164456 | 68670.000000 | 7177.048495 |
| 0.41 | 8883 | 59 | 566 | 60 | 0.504202 | 0.095847 | 0.161074 | 68805.000000 | 7191.158027 |
| 0.42 | 8884 | 58 | 569 | 57 | 0.495652 | 0.091054 | 0.153846 | 69150.000000 | 7227.215719 |
| 0.43 | 8887 | 55 | 574 | 52 | 0.485981 | 0.083067 | 0.141883 | 69705.000000 | 7285.221572 |
| 0.44 | 8892 | 50 | 579 | 47 | 0.484536 | 0.075080 | 0.130014 | 70230.000000 | 7340.091973 |
| 0.45 | 8895 | 47 | 582 | 44 | 0.483516 | 0.070288 | 0.122734 | 70545.000000 | 7373.014214 |
| 0.46 | 8898 | 44 | 584 | 42 | 0.488372 | 0.067093 | 0.117978 | 70740.000000 | 7393.394649 |
| 0.47 | 8898 | 44 | 586 | 40 | 0.476190 | 0.063898 | 0.112676 | 70980.000000 | 7418.478261 |
| 0.48 | 8903 | 39 | 588 | 38 | 0.493506 | 0.060703 | 0.108108 | 71145.000000 | 7435.723244 |
| 0.49 | 8906 | 36 | 594 | 32 | 0.470588 | 0.051118 | 0.092219 | 71820.000000 | 7506.270903 |
| 0.50 | 8911 | 31 | 596 | 30 | 0.491803 | 0.047923 | 0.087336 | 71985.000000 | 7523.515886 |
| 0.51 | 8911 | 31 | 598 | 28 | 0.474576 | 0.044728 | 0.081752 | 72225.000000 | 7548.599498 |
| 0.52 | 8912 | 30 | 601 | 25 | 0.454545 | 0.039936 | 0.073421 | 72570.000000 | 7584.657191 |
| 0.53 | 8915 | 27 | 603 | 23 | 0.460000 | 0.036741 | 0.068047 | 72765.000000 | 7605.037625 |
| 0.54 | 8918 | 24 | 604 | 22 | 0.478261 | 0.035144 | 0.065476 | 72840.000000 | 7612.876254 |
| 0.55 | 8920 | 22 | 607 | 19 | 0.463415 | 0.030351 | 0.056972 | 73170.000000 | 7647.366221 |
| 0.56 | 8921 | 21 | 607 | 19 | 0.475000 | 0.030351 | 0.057057 | 73155.000000 | 7645.798495 |
| 0.57 | 8922 | 20 | 608 | 18 | 0.473684 | 0.028754 | 0.054217 | 73260.000000 | 7656.772575 |
| 0.58 | 8923 | 19 | 610 | 16 | 0.457143 | 0.025559 | 0.048411 | 73485.000000 | 7680.288462 |
| 0.59 | 8924 | 18 | 613 | 13 | 0.419355 | 0.020767 | 0.039574 | 73830.000000 | 7716.346154 |
| 0.60 | 8926 | 16 | 614 | 12 | 0.428571 | 0.019169 | 0.036697 | 73920.000000 | 7725.752508 |
| 0.61 | 8928 | 14 | 616 | 10 | 0.416667 | 0.015974 | 0.030769 | 74130.000000 | 7747.700669 |
| 0.62 | 8930 | 12 | 619 | 7 | 0.368421 | 0.011182 | 0.021705 | 74460.000000 | 7782.190635 |
| 0.63 | 8932 | 10 | 620 | 6 | 0.375000 | 0.009585 | 0.018692 | 74550.000000 | 7791.596990 |
| 0.64 | 8933 | 9 | 620 | 6 | 0.400000 | 0.009585 | 0.018721 | 74535.000000 | 7790.029264 |
| 0.65 | 8934 | 8 | 621 | 5 | 0.384615 | 0.007987 | 0.015649 | 74640.000000 | 7801.003344 |
| 0.66 | 8934 | 8 | 621 | 5 | 0.384615 | 0.007987 | 0.015649 | 74640.000000 | 7801.003344 |
| 0.67 | 8935 | 7 | 621 | 5 | 0.416667 | 0.007987 | 0.015674 | 74625.000000 | 7799.435619 |
| 0.68 | 8936 | 6 | 621 | 5 | 0.454545 | 0.007987 | 0.015699 | 74610.000000 | 7797.867893 |
| 0.69 | 8936 | 6 | 621 | 5 | 0.454545 | 0.007987 | 0.015699 | 74610.000000 | 7797.867893 |
| 0.70 | 8936 | 6 | 621 | 5 | 0.454545 | 0.007987 | 0.015699 | 74610.000000 | 7797.867893 |
| 0.71 | 8938 | 4 | 622 | 4 | 0.500000 | 0.006390 | 0.012618 | 74700.000000 | 7807.274247 |
| 0.72 | 8938 | 4 | 622 | 4 | 0.500000 | 0.006390 | 0.012618 | 74700.000000 | 7807.274247 |
| 0.73 | 8938 | 4 | 622 | 4 | 0.500000 | 0.006390 | 0.012618 | 74700.000000 | 7807.274247 |
| 0.74 | 8939 | 3 | 622 | 4 | 0.571429 | 0.006390 | 0.012638 | 74685.000000 | 7805.706522 |
| 0.75 | 8939 | 3 | 622 | 4 | 0.571429 | 0.006390 | 0.012638 | 74685.000000 | 7805.706522 |
| 0.76 | 8939 | 3 | 622 | 4 | 0.571429 | 0.006390 | 0.012638 | 74685.000000 | 7805.706522 |
| 0.77 | 8939 | 3 | 623 | 3 | 0.500000 | 0.004792 | 0.009494 | 74805.000000 | 7818.248328 |
| 0.78 | 8940 | 2 | 623 | 3 | 0.600000 | 0.004792 | 0.009509 | 74790.000000 | 7816.680602 |
| 0.79 | 8941 | 1 | 623 | 3 | 0.750000 | 0.004792 | 0.009524 | 74775.000000 | 7815.112876 |
| 0.80 | 8941 | 1 | 623 | 3 | 0.750000 | 0.004792 | 0.009524 | 74775.000000 | 7815.112876 |
| 0.81 | 8941 | 1 | 624 | 2 | 0.666667 | 0.003195 | 0.006359 | 74895.000000 | 7827.654682 |
| 0.82 | 8942 | 0 | 624 | 2 | 1.000000 | 0.003195 | 0.006369 | 74880.000000 | 7826.086957 |
| 0.83 | 8942 | 0 | 624 | 2 | 1.000000 | 0.003195 | 0.006369 | 74880.000000 | 7826.086957 |
| 0.84 | 8942 | 0 | 624 | 2 | 1.000000 | 0.003195 | 0.006369 | 74880.000000 | 7826.086957 |
| 0.85 | 8942 | 0 | 624 | 2 | 1.000000 | 0.003195 | 0.006369 | 74880.000000 | 7826.086957 |
| 0.86 | 8942 | 0 | 625 | 1 | 1.000000 | 0.001597 | 0.003190 | 75000.000000 | 7838.628763 |
| 0.87 | 8942 | 0 | 625 | 1 | 1.000000 | 0.001597 | 0.003190 | 75000.000000 | 7838.628763 |
| 0.88 | 8942 | 0 | 625 | 1 | 1.000000 | 0.001597 | 0.003190 | 75000.000000 | 7838.628763 |
| 0.89 | 8942 | 0 | 625 | 1 | 1.000000 | 0.001597 | 0.003190 | 75000.000000 | 7838.628763 |
| 0.90 | 8942 | 0 | 626 | 0 | 0.000000 | 0.000000 | 0.000000 | 75120.000000 | 7851.170569 |
| 0.91 | 8942 | 0 | 626 | 0 | 0.000000 | 0.000000 | 0.000000 | 75120.000000 | 7851.170569 |
| 0.92 | 8942 | 0 | 626 | 0 | 0.000000 | 0.000000 | 0.000000 | 75120.000000 | 7851.170569 |
| 0.93 | 8942 | 0 | 626 | 0 | 0.000000 | 0.000000 | 0.000000 | 75120.000000 | 7851.170569 |
| 0.94 | 8942 | 0 | 626 | 0 | 0.000000 | 0.000000 | 0.000000 | 75120.000000 | 7851.170569 |
| 0.95 | 8942 | 0 | 626 | 0 | 0.000000 | 0.000000 | 0.000000 | 75120.000000 | 7851.170569 |

Selected threshold (minimum unrounded OOF cost_per_1000): **0.09** (cost_per_1000=5664.193144 INR). Tied minimum-cost thresholds: 0.09. Tie-break rule (if any): lowest threshold (favors cancellation detection); not needed beyond recorded tie set.

OOF cost at 0.50: 7523.515886 INR/1000. Selected OOF cost: 5664.193144 INR/1000. Absolute reduction: 1859.322742 INR/1000 (24.713482%).

### Frozen threshold artifact

Saved before test evaluation: `models/cancel_threshold.json`

```json
{
  "threshold": 0.09,
  "model": "LogisticRegression() [A_logreg_default]",
  "selection_method": "training OOF business-cost minimization",
  "false_negative_cost_inr": 120,
  "false_positive_cost_inr": 15,
  "oof_cost_per_1000": 5664.193143812709
}
```

### Held-out test evaluation (after threshold frozen)

Fresh selected pipeline fit on all 9568 training rows; evaluated on `data/test.csv` (2392 rows, 2235 neg / 157 pos). Same probabilities evaluated at frozen threshold and at 0.5.

Confusion matrix at threshold 0.50:

| | Pred 0 | Pred 1 |
| --- | ---: | ---: |
| Actual 0 | TN=2227 | FP=8 |
| Actual 1 | FN=144 | TP=13 |

Confusion matrix at selected threshold 0.09:

| | Pred 0 | Pred 1 |
| --- | ---: | ---: |
| Actual 0 | TN=1842 | FP=393 |
| Actual 1 | FN=60 | TP=97 |

| Operating point | threshold | TN | FP | FN | TP | precision | recall | f1 | total_cost_inr | cost_per_1000_inr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default 0.50 | 0.50 | 2227 | 8 | 144 | 13 | 0.619048 | 0.082803 | 0.146067 | 17400.000000 | 7274.247492 |
| Selected 0.09 | 0.09 | 1842 | 393 | 60 | 97 | 0.197959 | 0.617834 | 0.299845 | 13095.000000 | 5474.498328 |

Test cost comparison (selected vs 0.50): absolute reduction 1799.749164 INR/1000 (24.741379%).
Dummy never-cancel baseline (test): total 18840.00 INR, 7876.254181 INR/1000.
Task 11 0.5 confusion reference match: YES (expected TN=2227 FP=8 FN=144 TP=13, total 17400 INR, cost/1000=7274.247492).

### Business interpretation

- The selected threshold (0.09) is lower 0.50, trading more false-positive flags for fewer missed cancellations under the assignment cost assumptions (FN=120 INR, FP=15 INR).
- Versus 0.50 on test: additional cancellations detected = 84 (FN 144->60); additional false-positive flags = 385 (FP 8->393); net test cost change = 1799.749164 INR/1000 (24.741379%).
- Threshold changes only the decision rule (`prob >= threshold`); it does not change predicted probabilities, their ranking, PR-AUC, or model parameters.
- The test set was not used to optimize/select the threshold; using test data for selection would leak evaluation information and bias the reported operating-point cost.
- Probabilities are model scores used for ranking/thresholding; this report does not claim perfect calibration without calibration evidence.

### Reproducibility (Task 14)

```powershell
.\.venv\Scripts\python.exe scripts\partB_cancel_threshold.py
.\.venv\Scripts\python.exe tests\test_cancel_threshold.py
```

## Task 15 - Explanation with SHAP (XGBoost explanation model)

### Purpose / production-model distinction

- Task 15 trains a separate XGBoost explanation model as required by the assignment (Tree SHAP). It is **not** the production classifier.
- Production classifier remains unchanged: `A_logreg_default` (`LogisticRegression()`, default params), Task 12 mean CV PR-AUC=0.265118297854, frozen threshold=0.09 in `models/cancel_threshold.json` (unchanged).
- No threshold optimization/selection was performed for XGBoost; the 0.09 threshold belongs to the Logistic Regression production model only.

### XGBoost explanation model (Task 12 config, training-only fit)

Config: `n_estimators=200, max_depth=3, learning_rate=0.1, objective='binary:logistic', eval_metric='logloss', tree_method='hist', random_state=42, n_jobs=1`.
scale_pos_weight = neg/pos = 8942/626 = 14.284345047923 (computed from full original training labels).
- Fit on all 9568 training rows only; no hyperparameter tuning/resampling/early stopping. Pipeline reused from Task 12 builder (`E_xgboost_scaled`) with leak-free `FunctionTransformer(build_features, kw_args={'freq_counts': frozen train freq})` + tree preprocessing (median+scale numeric, most-frequent+full one-hot, drop=None) + XGBoost.

### SHAP setup

- SHAP version: `0.54.1`. Explainer: `shap.TreeExplainer(model, data=None, model_output='raw', feature_perturbation='tree_path_dependent')` (tree-path-dependent; raw log-odds margin).
- SHAP values computed for all transformed test observations (2392 rows). Matrix shape: 2392 rows x 37 features; base values shape [2392].
- Transformed feature count=37; feature names/order taken from fitted preprocessor and verified to match estimator input (`n_features_in_=37`). Prohibited features absent; test rows not used for fitting; order IDs aligned.

### Global importance (all 2392 test orders)

Mean absolute SHAP = mean(|SHAP value|) per transformed feature (raw-margin contribution magnitude; not causal; not direction-consistent).

| Rank | Feature | Mean abs(SHAP) | Brief interpretation |
| ---: | --- | ---: | --- |
| 1 | `num__rider_load` | 0.493507146835 | Higher rider load contributes to cancellation-risk margin. |
| 2 | `num__distance_km` | 0.486275315285 | Longer delivery distance has large average margin impact. |
| 3 | `num__order_value_inr` | 0.462814331055 | Order value affects cancellation risk after other features. |
| 4 | `cat__payment_mode_cod` | 0.438891768456 | Cash-on-delivery status shifts risk relative to non-COD baseline. |
| 5 | `num__promo_used` | 0.261601269245 | High average absolute raw-margin contribution in this XGBoost explanation model. |

### Selected test orders (XGBoost predictions only; deterministic order_id tie-break)

Selection reference median predicted probability: 0.253032237291.

| Case | order_id | actual cancelled | XGBoost predicted probability | XGBoost raw log-odds margin | SHAP base value |
| --- | --- | ---: | ---: | ---: | ---: |
| Highest predicted p | 107570 | 1 | 0.961536824703 | 3.218831777573 | -0.001551128109 |
| Median predicted p | 106399 | 0 | 0.253313034773 | -1.081019997597 | -0.001551128109 |
| Lowest predicted p | 104266 | 0 | 0.004039531574 | -5.507578849792 | -0.001551128109 |

#### Highest predicted p: 107570

| Feature | transformed value | original/engineered value | SHAP contribution (signed) | Direction |
| --- | ---: | --- | ---: | --- |
| `num__distance_km` | 2.400471 | 10.660000 | 0.955900549889 | increases cancellation-risk margin |
| `cat__weather_heavy_rain` | 1.000000 | heavy_rain | 0.912245273590 | increases cancellation-risk margin |
| `cat__payment_mode_cod` | 1.000000 | cod | 0.594982147217 | increases cancellation-risk margin |

Business explanation (highest): For order 107570 (actual cancelled=1), the XGBoost explanation model assigned high cancellation risk (p=0.962) mainly because distance_km=10.660 (raised the XGBoost log-odds margin); weather=heavy_rain (raised the XGBoost log-odds margin).

#### Median predicted p: 106399

| Feature | transformed value | original/engineered value | SHAP contribution (signed) | Direction |
| --- | ---: | --- | ---: | --- |
| `num__order_value_inr` | -0.113762 | 709.000000 | -0.440733641386 | decreases cancellation-risk margin |
| `cat__payment_mode_cod` | 0.000000 | wallet | -0.391657650471 | decreases cancellation-risk margin |
| `num__rider_load` | 0.005502 | 2.000000 | -0.159704431891 | decreases cancellation-risk margin |

Business explanation (median): For order 106399 (actual cancelled=0), the XGBoost explanation model assigned moderate cancellation risk (p=0.253) mainly because order_value_inr=709.000 (lowered the XGBoost log-odds margin); payment_mode=wallet (lowered the XGBoost log-odds margin).

#### Lowest predicted p: 104266

| Feature | transformed value | original/engineered value | SHAP contribution (signed) | Direction |
| --- | ---: | --- | ---: | --- |
| `num__avg_prep_min` | 2.436341 | 30.900000 | -1.774336457253 | decreases cancellation-risk margin |
| `num__rider_load` | -1.417234 | 0.000000 | -1.314823985100 | decreases cancellation-risk margin |
| `num__promo_used` | 1.538005 | 1 | -0.986947238445 | decreases cancellation-risk margin |

Business explanation (lowest): For order 104266 (actual cancelled=0), the XGBoost explanation model assigned low cancellation risk (p=0.004) mainly because avg_prep_min (original value missing; transformed feature value shown: 2.436) (lowered the XGBoost log-odds margin); rider_load=0.000 (lowered the XGBoost log-odds margin).

### Numerical additivity verification (all features)

| order_id | base value | sum(all SHAP values) | reconstructed margin (base+sum) | actual XGBoost raw margin | abs difference | PASS (<=1e-4) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 107570 | -0.001551128109 | 3.220381736755 | 3.218830608646 | 3.218831777573 | 1.168926246464e-06 | PASS |
| 106399 | -0.001551128109 | -1.079468607903 | -1.081019736012 | -1.081019997597 | 2.615852281451e-07 | PASS |
| 104266 | -0.001551128109 | -5.506025314331 | -5.507576442440 | -5.507578849792 | 2.407352440059e-06 | PASS |

Sigmoid consistency check (raw margin -> probability):

| order_id | sigmoid(raw margin) | XGBoost predict_proba | abs diff |
| --- | ---: | ---: | ---: |
| 107570 | 0.961536832537 | 0.961536824703 | 7.834097148773e-09 |
| 106399 | 0.253313040122 | 0.253313034773 | 5.349281351208e-09 |
| 104266 | 0.004039531487 | 0.004039531574 | 8.636106066384e-11 |

Printed assertion results (additivity <=1e-4): 107570=PASS, 106399=PASS, 104266=PASS.

### Limitations / notes

- Explanations are local/global SHAP on the XGBoost explanation model (raw margin), not causal effects and not probability percentage-point attributions.
- SHAP values depend on feature engineering/preprocessing and model structure; transformed/standardized feature values are not original physical units unless converted.
- Class-weighted/scaled XGBoost probabilities are not claimed to be perfectly calibrated real-world probabilities.
- Production model/threshold remain the Task 12/14 Logistic Regression + 0.09; XGBoost model not saved as official cancellation pipeline.

### Task 14 documentation verification

- Complete 91-row OOF threshold sweep already present in Task 14 report section (0.05-0.95 rows verified). No supplementary CSV/table correction needed; threshold 0.09 remains the minimum-cost operating point.

### Reproducibility (Task 15)

```powershell
.\.venv\Scripts\python.exe scripts\partB_cancel_shap.py
.\.venv\Scripts\python.exe tests\test_cancel_shap.py
```

## Task 16 - Final classifier artefact

> Restoration note (2026-12-11): this section was reconstructed with the existing `render_task16_section()` helper after it was lost from the report by a Task 15 report-upsert bug. The official model was not retrained or overwritten. The serialization/reload, fresh-process and test-metric checks below were re-executed as inference-only checks against the unchanged 3595-byte artefact; the historical Task 16 evidence remains consistent with the frozen SHA-256.

### Final production classifier (frozen)

- Selected classifier (Task 12, unchanged): `A_logreg_default` = `LogisticRegression()` (default params, `class_weight=None`), mean CV PR-AUC=0.265118297854. Threshold (Task 14, unchanged): `0.09` (`models/cancel_threshold.json`).
- XGBoost SHAP model (Task 15) is explanation-only and was not used/saved as production classifier.

### Pipeline / fit

- Built via Task 12 `build_pipeline('A_logreg_default', freq_counts)` and fit on full `data/train.csv` (9568 rows, cancelled target) only. No test fitting/tuning/threshold changes.
- Pipeline steps: `features` = `FunctionTransformer(build_features, kw_args={'freq_counts': <frozen train dict>})` (train-only; 240 restaurant IDs; counts sum 9568; unseen restaurant_id -> 0) -> `preprocess` = median+StandardScaler numeric + most-frequent+OneHotEncoder(`drop='first'`, `handle_unknown='ignore'`) categorical -> `model` = `LogisticRegression()`.
- Transformed feature count: 32 (expected drop-first count 32; verified). Forbidden features excluded.

### Saved artefact

- Official model: `models/cancel_pipeline.joblib` (fitted sklearn Pipeline via `joblib.dump(pipeline, path, compress=3)`).
- Size: 3595 bytes (0.003428 MB), < 25 MB = True. SHA-256: `ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab`.
- Security warning: **Never load a joblib or pickle model file from an untrusted source, because deserialization can execute arbitrary code.**

### Threshold artefact / decision rule

- Threshold JSON (unchanged, verified): `models/cancel_threshold.json` value=0.09; SHA-256 unchanged=True (76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27).
- Decision rule (external threshold): `cancel_probability = pipeline.predict_proba(raw_orders)[:, positive_class_index]`; `flag = (cancel_probability >= 0.09).astype(int)`. `positive_class_index` corresponds to class 1 (verified). `pipeline.predict()` is default 0.5 and is not the production 0.09 rule.

### Serialization / reload verification (5 deterministic complete-input test rows)

| order_id | actual cancelled | prob before | prob after | abs diff | flag@0.5 | flag@0.09 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100005 | 0 | 0.054064466631 | 0.054064466631 | 0.000e+00 | 0 | 0 |
| 100006 | 0 | 0.008706604619 | 0.008706604619 | 0.000e+00 | 0 | 0 |
| 100008 | 0 | 0.106352551059 | 0.106352551059 | 0.000e+00 | 0 | 1 |
| 100014 | 0 | 0.013929562889 | 0.013929562889 | 0.000e+00 | 0 | 0 |
| 100017 | 0 | 0.020040304337 | 0.020040304337 | 0.000e+00 | 0 | 0 |

Max abs prob diff before/after reload: 0.000e+00 (<=1e-9). Fresh-process load/predict OK: True.

### Reproduced test metrics (held-out test, 2392 rows)

PR-AUC (positive-class probabilities): 0.329525

| Operating point | TN | FP | FN | TP | precision | recall | f1 | total cost INR | cost/1000 INR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| threshold 0.50 | 2227 | 8 | 144 | 13 | 0.619048 | 0.082803 | 0.146067 | 17400.00 | 7274.247 |
| threshold 0.09 | 1842 | 393 | 60 | 97 | 0.197959 | 0.617834 | 0.299845 | 13095.00 | 5474.498 |

Cost reduction at 0.09 vs 0.5: 24.741% (test, reporting-only verification).

### Stage 3 preprocessing handoff

- Reuse fitted preprocessing from the saved Stage 2 pipeline (no refit): `pipe = joblib.load('models/cancel_pipeline.joblib')`; `prep = Pipeline(pipe.steps[:-1])`; `Xt = prep.transform(raw_df)` (or `pipe[:-1].transform(raw_df)`).
- Verified transform-only extraction: train shape (9568, 32), test shape (2392, 32), finite values, row alignment preserved, feature names from `pipe.named_steps['preprocess'].get_feature_names_out()` (count 32).

### Reproducibility (Task 16)

```powershell
.\.venv\Scripts\python.exe scripts\partB_cancel_save_model.py
.\.venv\Scripts\python.exe tests\test_cancel_saved_model.py
```

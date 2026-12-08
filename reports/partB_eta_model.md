# Part B Stage 1 - Delivery-time (ETA) regression

> Scope of this report: Stage 1 tasks **1 to 4 only** (problem framing, baseline,
> feature engineering, leakage register, linear regression, KNN and regularised
> Ridge/Lasso/ElasticNet models). Tree ensembles, final tuning, residual analysis
> and the saved artefact are not implemented yet, and no Stage 2 or Stage 3 work is
> included.

## 1. Problem framing

The business brief is "show customers a delivery time they can trust". Translated
into a precise machine-learning problem:

| Item | Decision |
| --- | --- |
| Target | `delivery_time_min` (delivery time in minutes). |
| Problem type | Supervised **regression** on the Part A train/test split. |
| Primary metric | **RMSE** (root mean squared error), measured in minutes. |
| Why RMSE | Same units as the target, penalises large ETA misses more than small ones, and is directly comparable across models. |
| Business objective | Give customers an honest, trustworthy delivery estimate so they can plan; large errors are worse than small ones. |
| Baseline | Predict the **training-set mean** `delivery_time_min` for every order. |
| Success criterion | The final model must reduce **test RMSE by at least 30%** relative to the baseline. |

### Baseline (reporting only)

The baseline uses only the training-set mean and never looks at the test set to
make a choice.

| Quantity | Value |
| --- | ---: |
| Training rows | 9,568 |
| Test rows | 2,392 |
| Baseline prediction (training mean) | 53.916607 minutes |
| **Baseline test RMSE** | **14.749624 minutes** |
| 30% reduction target (test RMSE) | **10.324737 minutes or less** |

The baseline test RMSE is a reporting figure only. It is **not** used for model
selection, tuning or feature selection. Whether the final model meets the 30%
target will be judged later from the single `FINAL` row of
`experiments/experiment_log.csv`.

Reproduce the baseline and the feature/preprocessing sanity check with:

```powershell
.venv\Scripts\python.exe scripts\partB_eta_baseline.py
```

## 2. Feature engineering

`src/features.py` implements the single entry point:

```python
def build_features(df, freq_counts):
    ...
```

`build_features` is designed to be the **first step of every saved pipeline**:

```python
from sklearn.preprocessing import FunctionTransformer

feature_step = FunctionTransformer(
    build_features, kw_args={"freq_counts": freq_counts}
)
```

The training frequency dictionary is computed once, from the training set only:

```python
freq_counts = train["restaurant_id"].value_counts().to_dict()
```

The dictionary uses no target, so computing it once on the whole training set is
acceptable. Passing it through `kw_args` means it travels inside the pickled
pipeline and is **never recomputed from incoming prediction data**. An id that is
absent from the dictionary receives a frequency of `0`.

### Transformations performed

1. **Restaurant join** - left join `data/restaurants.csv` on `restaurant_id`
   (many-to-one), adding `cuisine`, `rating`, `avg_prep_min` and `price_tier`.
   The left join keeps every order row.
2. **Hour** - extracted from `order_ts` using `pd.to_datetime`.
3. **Peak-hour flag** - `is_peak_hour = 1` for hours 19, 20 and 21 inclusive,
   `0` otherwise.
4. **Cyclical hour** - `hour_sin = sin(2*pi*hour/24)` and
   `hour_cos = cos(2*pi*hour/24)`.
5. **Restaurant frequency encoding** - `restaurant_freq` looked up from
   `freq_counts`; missing/unseen ids get `0`.
6. **Interaction feature** - `distance_x_rain = distance_km * rain_indicator`
   where `rain_indicator` is 1 for `rain` and `heavy_rain`, else 0.
7. **Binned feature** - `distance_band` with fixed cut points:
   `(-inf, 2]` = `short`, `(2, 5]` = `medium`, `(5, inf]` = `long`; a missing
   distance is its own `missing` bucket.

### Feature columns (20)

- Numeric (15): `items`, `order_value_inr`, `distance_km`, `prep_time_min`,
  `rider_load`, `promo_used`, `hour`, `is_peak_hour`, `hour_sin`, `hour_cos`,
  `restaurant_freq`, `distance_x_rain`, `rating`, `avg_prep_min`, `price_tier`.
- Categorical (5): `city`, `weather`, `payment_mode`, `cuisine`,
  `distance_band`.

## 3. Leakage register

Every original `orders.csv` column is listed with its status. Columns marked
**Excluded** never enter the model feature set.

| Column | Status | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Identifier only; no generalisable signal and would let the model memorise rows. |
| `customer_id` | Excluded | Identifier only; not a behavioural feature at order time. |
| `restaurant_id` | Excluded (raw) | Replaced by the training-set frequency encoding `restaurant_freq`; the raw id would let the model memorise arbitrary values. |
| `order_ts` | Excluded (raw) | Raw timestamp replaced by deterministic `hour`, `is_peak_hour`, `hour_sin` and `hour_cos` features. |
| `city` | Kept | Known at order time; categorical demand/route context. |
| `items` | Kept | Known at order time; basket size proxies handover/loading time. |
| `order_value_inr` | Kept | Known at order time; basket value context. |
| `distance_km` | Kept | Known at order time; strongest Part A correlate of delivery time. |
| `prep_time_min` | **Kept** | Restaurant's expected preparation estimate, **known when the ETA is shown** (set when the order is accepted and used to quote the estimate). |
| `rider_load` | **Kept** | Current number of orders already assigned to the rider, **known to the dispatch system when the estimate is produced**. |
| `weather` | Kept | Known at order time; also drives the `distance_x_rain` interaction. |
| `payment_mode` | Kept | Known at order time; categorical context. |
| `promo_used` | Kept | Known at order time (0/1). |
| `delivery_time_min` | Excluded | **Stage 1 regression target** - the value being predicted. |
| `cancelled` | Excluded | Stage 2 classification target (0/1) and a post-order outcome not known when the ETA is shown. |
| `refund_issued` | Excluded | Post-delivery outcome, available only after an order has failed or been refunded. |
| `is_value_outlier` | Excluded (derived) | Part A audit flag derived from training IQR fences on `order_value_inr`; not a stable production input. Not an original `orders.csv` column. |

### Availability decisions for `prep_time_min` and `rider_load`

Both are **kept**, because both are available at the moment the customer sees the
ETA:

- `prep_time_min` is the restaurant's expected kitchen preparation time. It is
  part of the quote computed at order acceptance, before the ETA is displayed,
  so it is not a future or outcome variable.
- `rider_load` is the number of orders already assigned to the rider in the
  dispatch system at estimate time. It describes the current state of the fleet,
  not a post-delivery result.

Neither column is derived from `delivery_time_min`, `cancelled` or
`refund_issued`, so keeping them does not leak the target or a future outcome.
The Part E serving feature list will follow this decision.

## 4. Planned preprocessing

After `build_features`, the saved pipeline will use a `ColumnTransformer` fitted
on training data only:

| Feature group | Steps |
| --- | --- |
| Numeric (15 columns) | `SimpleImputer(strategy="median")` then `StandardScaler()`. |
| Categorical (5 columns) | `SimpleImputer(strategy="most_frequent")` then `OneHotEncoder(handle_unknown="ignore")`. |

- **Unknown categories** at prediction time are ignored by the encoder, so a new
  `city`, `weather`, `payment_mode`, `cuisine` or `distance_band` value does not
  crash serving.
- **`drop="first"`** is used for the linear-family models (linear regression,
  Ridge, Lasso, ElasticNet). Keeping every dummy next to an intercept makes the
  dummies of one variable sum to 1, so the design matrix is rank-deficient and
  individual coefficients are not identifiable. Tree-based models may keep the
  full one-hot encoding.
- **Imputation, scaling and one-hot categories are all fitted on the training
  data only.** The test set is transformed with those fitted statistics.

### Full-column-rank confirmation

The linear-family preprocessing (`drop="first"`) was fitted on the training set
and the rank of the design matrix including an intercept was checked:

| Check | Value |
| --- | ---: |
| Transformed `X` shape | (9568, 32) |
| `rank([1, X])` | 33 |
| `X.shape[1] + 1` | 33 |
| Full column rank | **Yes** |

## 5. Linear regression (task 3)

Protocol:

- One full pipeline: `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`
  -> `ColumnTransformer` (median imputation + `StandardScaler` for numeric,
  most-frequent imputation + `OneHotEncoder(drop="first", handle_unknown="ignore")`
  for categorical) -> `LinearRegression`.
- The single ETA validation split is defined once in
  `src/features.py::eta_validation_split`: an 80/20 random split of the Part A
  training set with `test_size=0.2, random_state=42`. Every Stage 1 validation
  figure will reuse it.
- `freq_counts` is computed once from the full Part A training set
  (`train["restaurant_id"].value_counts().to_dict()`); the assignment explicitly
  permits this because the counts use no target. The dictionary is passed through
  `kw_args` so it travels inside the pipeline and is never recomputed from new
  data. Imputation, scaling and one-hot categories are still fitted on training
  data only (inside the pipeline fit/CV fold).
- The test set is **not read at all** in task 3.

| Metric | RMSE (minutes) |
| --- | ---: |
| Training RMSE (in-sample, 80% part) | 4.815183 |
| Validation RMSE (held-out 20% part) | 4.581705 |

### Three largest coefficients by absolute magnitude

The numeric features are standardised, so a numeric coefficient is the change in
predicted minutes per **one-standard-deviation** increase. The per-raw-unit value
is shown for interpretation.

| Rank | Feature | Coefficient (minutes) | Interpretation |
| ---: | --- | ---: | --- |
| 1 | `weather=heavy_rain` | +13.726914 | Heavy rain adds about **13.73 minutes** to the ETA relative to the baseline weather category **`clear`**. |
| 2 | `distance_km` | +11.151488 | A 1-SD increase in distance (1 SD = 2.705 km) adds about **11.15 minutes**, i.e. about **+4.12 minutes per km**. |
| 3 | `weather=rain` | +5.797923 | Rain adds about **5.80 minutes** relative to the baseline weather category **`clear`**. |

All categorical coefficients in this table are differences from their dropped
baseline category. The full set of baselines is:
`city = Bengaluru`, `weather = clear`, `payment_mode = card`,
`cuisine = Biryani`, `distance_band = long`.

## 6. K-nearest neighbours (task 3)

KNN uses exactly the same feature engineering and preprocessing (numeric features
are scaled). `KNeighborsRegressor` was evaluated by 5-fold cross-validation on the
**Part A training set** with `KFold(n_splits=5, shuffle=True, random_state=42)`
and `scoring="neg_root_mean_squared_error"`. Every odd `k` from 3 to 31 was
evaluated. The test set was not used.

| k | Mean CV RMSE (minutes) | Std CV RMSE |
| ---: | ---: | ---: |
| 3 | 7.755733 | 0.069025 |
| 5 | 7.304361 | 0.082849 |
| 7 | 7.129585 | 0.060507 |
| 9 | 7.085804 | 0.062031 |
| **11** | **7.054709** | **0.060464** |
| 13 | 7.063746 | 0.066950 |
| 15 | 7.067733 | 0.076675 |
| 17 | 7.067122 | 0.091807 |
| 19 | 7.082194 | 0.101353 |
| 21 | 7.114544 | 0.090868 |
| 23 | 7.130481 | 0.094320 |
| 25 | 7.157373 | 0.101909 |
| 27 | 7.184008 | 0.099342 |
| 29 | 7.210229 | 0.092661 |
| 31 | 7.231668 | 0.101328 |

**Selected k = 11**, because it has the lowest mean cross-validated RMSE
(7.054709 minutes). The choice uses cross-validation only; `k = 9` and `k = 13`
are close, but both are worse.

### Assignment-compliance note (frequency encoding)

The assignment explicitly permits computing restaurant frequency counts once from
the complete Part A training set because the counts use no target, and requires
the exact pattern:

```python
freq_counts = train["restaurant_id"].value_counts().to_dict()
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
```

The final implementation follows this pattern: `build_features` is the first
pipeline step, wrapped in `FunctionTransformer`, with `freq_counts` passed via
`kw_args` and computed once from `data/train.csv`. The same training-derived
dictionary is therefore present during cross-validation/model comparison, which
is acceptable per the assignment. Imputation, scaling and one-hot categories are
still fitted on training data only inside each pipeline fit/CV training fold. The
test set is never used for fitting, frequency counts, or model selection. Unseen
restaurant IDs map to `0`.

## 7. Short comparison

| Model | Evaluation | RMSE (minutes) |
| --- | --- | ---: |
| Linear regression | 80/20 ETA validation split (fit on 80%, scored on 20%) | 4.581705 |
| KNN (`k = 11`) | 5-fold cross-validation on the training set | 7.054709 |

Linear regression is clearly better here: distance and weather enter the
synthetic ETA roughly additively, which a linear model captures directly, while
KNN in the scaled 32-column space is hurt by the curse of dimensionality. The two
numbers use different validation protocols (one 80/20 holdout versus 5-fold CV),
so this is a directional comparison rather than a strict head-to-head. Neither
number uses the test set for selection.

## 8. Verification performed

```powershell
.venv\Scripts\python.exe tests\test_features.py
.venv\Scripts\python.exe tests\test_eta_models.py
.venv\Scripts\python.exe scripts\partB_eta_linear_knn.py
```

`tests/test_features.py` (9 checks) passed:

1. Feature generation (expected columns, no row loss).
2. Restaurant join (joined values match `restaurants.csv`).
3. Frequency encoding uses the supplied dictionary and does not recompute counts.
4. Missing/unseen restaurant ids receive frequency `0`.
5. Cyclical hour `sin`/`cos` values.
6. Peak-hour flag for hours 18-22.
7. Interaction (`distance_x_rain`) and binned (`distance_band`) features.
8. No target leakage (feature list excludes leaky columns and is invariant to
   changes in `delivery_time_min`, `cancelled` and `refund_issued`).
9. Preprocessing keeps rows, produces finite values and yields a non-empty
   design matrix.

`tests/test_eta_models.py` (5 checks) passed:

1. Both the linear and KNN pipelines execute and `build_features` is the first
   step.
2. No target-leaky column appears among the encoded model feature names.
3. The scaler is fitted on the 80% training part only, not on the validation
   rows.
4. KNN evaluates all 15 required odd `k` values with 5-fold CV.
5. The validation split, linear coefficients and KNN CV table are reproducible.

## 9. Outstanding work

Stage 1 tasks 5-8 (tree ensembles, validation protocol, tuning, experiment log,
residual analysis and the saved `models/eta_pipeline.joblib`) are intentionally
**not** implemented in this milestone. Task 4 regularisation is complete and is
reported in section 10.

## 10. Regularisation (task 4)

Ridge, Lasso and ElasticNet reuse the exact same feature engineering and
preprocessing as the task 3 linear regression:

- First pipeline step:
  `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`,
  with `freq_counts = train["restaurant_id"].value_counts().to_dict()` computed
  once from `data/train.csv` and frozen inside the pipeline.
- Numeric features: median imputation + `StandardScaler`.
- Categorical features: most-frequent imputation +
  `OneHotEncoder(drop="first", handle_unknown="ignore")`.
- Model: `Ridge`, `Lasso` or `ElasticNet`.

Hyperparameters were selected with `GridSearchCV` over the **Part A training set
only** using `KFold(n_splits=5, shuffle=True, random_state=42)` and
`scoring="neg_root_mean_squared_error"`. The alpha grid is
`np.logspace(-4, 2, 10)` (10 values); ElasticNet additionally crosses
`l1_ratio âˆˆ {0.1, 0.5, 0.9}` (30 candidates). Lasso and ElasticNet use
`max_iter=100000` and no `ConvergenceWarning` was raised across all 250
candidate-fold fits. The test set is **not** read in this task.

### Best hyperparameters and cross-validated RMSE

| Model | Best hyperparameters | Mean CV RMSE (minutes) | Fold std |
| --- | --- | ---: | ---: |
| Ridge | `alpha = 1.0` | 4.782820 | 0.101452 |
| Lasso | `alpha = 0.01` | **4.781444** | 0.100087 |
| ElasticNet | `alpha = 0.002154434690031882`, `l1_ratio = 0.9` | 4.782085 | 0.101153 |

All three regularised models are essentially tied with the unregularised linear
regression validation RMSE (4.581705 on the single 80/20 split); at their chosen
strengths the penalties are mild and do not materially change predictive
accuracy. Lasso has the lowest mean CV RMSE of the three.

### Ridge grid results (sorted by rank)

| alpha | Mean CV RMSE | Fold std | Rank |
| ---: | ---: | ---: | ---: |
| 1 | 4.782820 | 0.101452 | 1 |
| 0.215443 | 4.782845 | 0.101639 | 2 |
| 0.0464159 | 4.782854 | 0.101679 | 3 |
| 0.01 | 4.782855 | 0.101688 | 4 |
| 0.00215443 | 4.782856 | 0.101690 | 5 |
| 0.000464159 | 4.782856 | 0.101690 | 6 |
| 0.0001 | 4.782856 | 0.101690 | 7 |
| 4.64159 | 4.782939 | 0.100618 | 8 |
| 21.5443 | 4.787782 | 0.097304 | 9 |
| 100 | 4.853178 | 0.088702 | 10 |

### Lasso grid results (sorted by rank)

| alpha | Mean CV RMSE | Fold std | Rank |
| ---: | ---: | ---: | ---: |
| 0.01 | 4.781444 | 0.100087 | 1 |
| 0.00215443 | 4.782000 | 0.101528 | 2 |
| 0.000464159 | 4.782609 | 0.101645 | 3 |
| 0.0001 | 4.782794 | 0.101677 | 4 |
| 0.0464159 | 4.794441 | 0.097123 | 5 |
| 0.215443 | 5.036387 | 0.084768 | 6 |
| 1 | 5.990014 | 0.080396 | 7 |
| 4.64159 | 9.817785 | 0.124166 | 8 |
| 21.5443 | 14.557348 | 0.082721 | 9 |
| 100 | 14.557348 | 0.082721 | 9 |

### ElasticNet grid results (sorted by rank)

| alpha | l1_ratio | Mean CV RMSE | Fold std | Rank |
| ---: | ---: | ---: | ---: | ---: |
| 0.00215443 | 0.9 | 4.782085 | 0.101153 | 1 |
| 0.000464159 | 0.9 | 4.782618 | 0.101564 | 2 |
| 0.000464159 | 0.5 | 4.782699 | 0.101249 | 3 |
| 0.0001 | 0.9 | 4.782796 | 0.101660 | 4 |
| 0.0001 | 0.5 | 4.782808 | 0.101592 | 5 |
| 0.0001 | 0.1 | 4.782821 | 0.101525 | 6 |
| 0.000464159 | 0.1 | 4.782822 | 0.100938 | 7 |
| 0.01 | 0.9 | 4.782969 | 0.098538 | 8 |
| 0.00215443 | 0.5 | 4.783094 | 0.099747 | 9 |
| 0.00215443 | 0.1 | 4.785063 | 0.098496 | 10 |
| 0.01 | 0.5 | 4.798798 | 0.094008 | 11 |
| 0.0464159 | 0.9 | 4.820898 | 0.092446 | 12 |
| 0.01 | 0.1 | 4.823279 | 0.091125 | 13 |
| 0.0464159 | 0.5 | 4.952141 | 0.083905 | 14 |
| 0.0464159 | 0.1 | 5.060888 | 0.080630 | 15 |
| 0.215443 | 0.9 | 5.188626 | 0.081391 | 16 |
| 0.215443 | 0.5 | 5.462591 | 0.077440 | 17 |
| 0.215443 | 0.1 | 5.683733 | 0.076271 | 18 |
| 1 | 0.9 | 6.205691 | 0.085872 | 19 |
| 1 | 0.5 | 7.148678 | 0.082970 | 20 |
| 1 | 0.1 | 7.861010 | 0.073440 | 21 |
| 4.64159 | 0.9 | 10.580643 | 0.106968 | 22 |
| 4.64159 | 0.5 | 11.624189 | 0.082282 | 23 |
| 4.64159 | 0.1 | 11.763046 | 0.071756 | 24 |
| 21.5443 | 0.1 | 14.000344 | 0.081339 | 25 |
| 21.5443 | 0.5 | 14.516793 | 0.083886 | 26 |
| 100 | 0.1 | 14.545463 | 0.082871 | 27 |
| 21.5443 | 0.9 | 14.557348 | 0.082721 | 28 |
| 100 | 0.5 | 14.557348 | 0.082721 | 28 |
| 100 | 0.9 | 14.557348 | 0.082721 | 28 |

### Lasso zero-valued coefficients (alpha = 0.01)

The fitted Lasso has **32 coefficients** (the 32 transformed features) and sets
**exactly 8** of them to zero:

| # | Zeroed transformed feature |
| ---: | --- |
| 1 | `num__items` |
| 2 | `num__hour_sin` |
| 3 | `num__hour_cos` |
| 4 | `num__price_tier` |
| 5 | `cat__city_Mumbai` |
| 6 | `cat__payment_mode_cod` |
| 7 | `cat__payment_mode_wallet` |
| 8 | `cat__cuisine_Pizza` |

A zeroed dummy with `drop="first"` does **not** mean the category has zero effect
on ETA in absolute terms. The dropped baseline category and the intercept absorb
the overall level, so a dummy coefficient measures the **difference from the
baseline category**. Setting `cat__payment_mode_cod` to zero therefore means
"cash-on-delivery is not distinguishable from the baseline payment mode `card`
once the other features are controlled for"; the category is effectively merged
into the baseline. The same reading applies to `cat__city_Mumbai` (not different
from baseline `Bengaluru`) and `cat__cuisine_Pizza` (not different from baseline
`Biryani`). For a standardised numeric feature, a zero coefficient means the
feature adds no information beyond the others (`items`, `hour_sin`, `hour_cos`,
`price_tier`). Coefficients are produced by coordinate descent, so the selected
zeros are exact (not merely tiny).

### Why L1 (Lasso) zeroes coefficients and L2 (Ridge) does not

- **Ridge (L2)** minimises `RSS + alpha * sum(beta_j^2)`. The quadratic penalty
  shrinks every coefficient smoothly toward zero as `alpha` grows, but its
  gradient is proportional to `beta_j`, so it becomes zero at `beta_j = 0` and
  never pushes a coefficient *exactly* to zero for a finite `alpha`. Ridge keeps
  every feature, just with smaller weights.
- **Lasso (L1)** minimises `RSS + alpha * sum(|beta_j|)`. The absolute-value
  penalty has a constant-magnitude subgradient at zero (a "kink"), so the
  coordinate-descent solution can sit exactly at `beta_j = 0` whenever a
  feature's correlation with the residual is below the threshold `alpha`. This is
  automatic feature selection: some coefficients are removed entirely.
- **ElasticNet** combines both penalties, so it can also zero coefficients (when
  its L1 share is non-zero) while keeping Ridge's grouping behaviour among
  correlated features. Its selected `l1_ratio = 0.9` is close to a pure Lasso.

### Full-column-rank confirmation (fitted design matrices)

For every fitted best estimator the training design matrix was rebuilt from the
fitted feature/preprocessing steps, an intercept column was prepended, and the
rank was compared with `X.shape[1] + 1`:

| Model | `X.shape[1]` | `rank([1, X])` | `X.shape[1] + 1` | Full column rank |
| --- | ---: | ---: | ---: | --- |
| Ridge | 32 | 33 | 33 | **Yes** |
| Lasso | 32 | 33 | 33 | **Yes** |
| ElasticNet | 32 | 33 | 33 | **Yes** |

`drop="first"` plus the intercept therefore yields identifiable linear-family
coefficients, as intended.

### Verification performed for task 4

```powershell
.venv\Scripts\python.exe scripts\partB_eta_regularisation.py
.venv\Scripts\python.exe tests\test_eta_regularisation.py
```

`tests/test_eta_regularisation.py` (9 checks) passed: grid/CV configuration,
model/parameter grids, assignment-required pipeline structure, all three models
fit and predict, zero-coefficient extraction, grid-search reporting plus Lasso
zero extraction, full-column-rank helper (cross-checked against the direct
`np.linalg.matrix_rank` computation), reproducibility of the grid search, and the
absence of any test-set dependency. No new dependencies were required: the
script uses the already pinned `numpy`, `pandas`, `scipy` and `scikit-learn`.

## Task 5: tree ensembles (Random Forest and XGBoost)

### Validation protocol (reusable split)

Task 5 uses the single ETA validation split defined in `src/features.py` as
`eta_validation_split(train, test_size=0.2, random_state=42)` (an 80/20 random
split, **no stratification**, because the target is continuous). The same helper
is already used by Task 3, so all Stage 1 holdout validation figures use
identical rows:

- total training rows: **9,568**
- fitting partition (80%): **7,654** rows
- validation partition (20%): **1,914** rows
- `random_state=42`; split indices verified reproducible and consistent with the existing Task 3 split.

`data/test.csv` was **not** used for training, tuning, early stopping, feature
importance, or model selection. The optional Random Forest test R-squared is
deferred to the final model stage (Task 6/8).

### Preprocessing and leakage prevention

- First pipeline step: assignment-required `FunctionTransformer(build_features,
  kw_args={"freq_counts": freq_counts})`, where `freq_counts` is computed once
  from the Part A training set (`restaurant_frequency_counts(train)`, i.e.
  `train["restaurant_id"].value_counts().to_dict()`) and frozen inside the
  pipeline.
- Feature engineering is unchanged (restaurant join, hour/peak-hour/cyclical
  hour, restaurant frequency encoding, `distance_x_rain` interaction, fixed-edge
  `distance_band`). Excluded/leaky columns remain excluded by `build_features`
  (`order_id`, `customer_id`, raw `restaurant_id`/`order_ts`, `delivery_time_min`,
  `cancelled`, `refund_issued`, `is_value_outlier`).
- Preprocessing: `ColumnTransformer` with median imputation + `StandardScaler`
  for numeric features and most-frequent imputation + `OneHotEncoder(drop=None,
  handle_unknown="ignore", sparse_output=False)` for categorical features (full
  one-hot encoding is kept for tree models, as permitted).
- Preprocessing was **fit exclusively on the 80% fitting partition** and used to
  transform the 20% validation partition (`fit_preprocessor_only` / the fitted
  pipeline). For XGBoost, both train and validation matrices were explicitly
  transformed by the same fitted preprocessing before `fit(..., eval_set=...)`,
  and identical transformed feature ordering/names were asserted.

### RandomForestRegressor (fitted on 80% partition)

Configuration (as required):

| Parameter | Value |
| --- | --- |
| `n_estimators` | 200 |
| `min_samples_leaf` | 10 |
| `bootstrap` | True |
| `oob_score` | True |
| `random_state` | 42 |
| `n_jobs` | -1 |

| Metric | Value |
| --- | ---: |
| OOB R-squared (`oob_score_`) | 0.861356 |
| Validation R-squared (20% ETA validation split) | 0.873802 |
| Validation RMSE | 5.166406 minutes |

**OOB vs validation R-squared:** The OOB R-squared is close to the holdout
validation R-squared (0.861356 vs 0.873802). OOB uses bootstrap out-of-bag
samples from the 80% fitting partition, while validation R-squared uses the
untouched 20% split; the small difference is expected from different evaluation
samples and gives no evidence of leakage.

### XGBRegressor (early stopping on same 20% validation split)

Configuration (installed XGBoost 3.4.1 supported API; `early_stopping_rounds`
passed to the estimator constructor, which this version supports):

| Parameter | Value |
| --- | --- |
| `n_estimators` | 1000 |
| `learning_rate` | 0.05 |
| `max_depth` | 6 |
| `objective` | `reg:squarederror` |
| `eval_metric` | `rmse` |
| `early_stopping_rounds` | 30 |
| `random_state` | 42 |
| `tree_method` | `hist` |

Early-stopping procedure: preprocessing/feature steps were fitted on the 80%
fitting partition only; the 80% train and 20% validation matrices were then
explicitly transformed with the same fitted preprocessing (identical feature
names/order asserted). `XGBRegressor` was fit with
`eval_set=[(X_val, y_val)]` and `verbose=False`, so early stopping evaluated the
validation RMSE after each boosting round and kept the best iteration. Early
stopping was used only for this validation-split fit (not inside
`cross_validate`/`GridSearchCV`/`randomized search`).

| Metric | Value |
| --- | ---: |
| Best iteration (zero-indexed) | 133 (= 134 boosting rounds) |
| Best validation score (`best_score`, RMSE) | 4.865026 |
| Validation RMSE | 4.865026 minutes |
| Validation R-squared | 0.888096 |

### Random Forest feature importance (top 5 transformed features)

#### Impurity-based importance (MDI, training fit)

| Rank | Transformed feature | Importance |
| ---: | --- | ---: |
| 1 | `num__distance_km` | 0.671344 |
| 2 | `num__prep_time_min` | 0.154089 |
| 3 | `num__distance_x_rain` | 0.060214 |
| 4 | `num__rider_load` | 0.025650 |
| 5 | `num__is_peak_hour` | 0.023531 |

#### Permutation importance (validation set, 10 repeats, `random_state=42`, scoring=`neg_root_mean_squared_error`)

Permutation importance is reported as the mean increase in RMSE after permuting a
feature (higher = more important), with repeat-to-repeat standard deviation.

| Rank | Transformed feature | Mean importance | Std |
| ---: | --- | ---: | ---: |
| 1 | `num__distance_km` | 10.952456 | 0.202275 |
| 2 | `num__prep_time_min` | 3.378407 | 0.082356 |
| 3 | `num__distance_x_rain` | 1.708041 | 0.075513 |
| 4 | `num__rider_load` | 0.707614 | 0.031692 |
| 5 | `num__is_peak_hour` | 0.649901 | 0.055285 |

### Why impurity and permutation importance may disagree (even though rankings match here)

Impurity (MDI) importance sums training-set impurity reductions credited to
splits on a feature, so it is biased toward features with larger numeric ranges
or many effective split opportunities and can overstate correlated/redundant
features. Permutation importance measures validation-set prediction degradation
after breaking a feature's relationship with the target, so it reflects
predictive usefulness on unseen data but can spread credit across correlated
features (permuting one correlated feature may hurt less). The two methods can
therefore rank features differently even when both are valid diagnostics; in
this run the top-five rankings happen to match, but their magnitudes/units and
the underlying criteria differ.

### Verification performed for task 5

```powershell
.\.venv\Scripts\python.exe tests\test_features.py
.\.venv\Scripts\python.exe scripts\partB_eta_tree_ensembles.py
.\.venv\Scripts\python.exe tests\test_eta_tree_ensembles.py
.\.venv\Scripts\python.exe tests\test_eta_models.py
.\.venv\Scripts\python.exe tests\test_eta_regularisation.py
```

Actual results (previously verified): `tests/test_features.py` passed (9/9).
`tests/test_eta_tree_ensembles.py` passed (8/8): reusable/reproducible split
consistent with Task 3, no fit/validation overlap, preprocessing fit only on 80%
with consistent transformed names/dimensions, Random Forest OOB + finite
validation metrics, XGBoost early stopping/best iteration + finite metrics,
valid/aligned feature-importance tables, no leaky feature names, and
deterministic reruns. Existing ETA tests also passed unchanged:
`tests/test_eta_models.py` (6/6) and `tests/test_eta_regularisation.py` (9/9).
The script rerun produced the same reported metrics (deterministic). `data/test.csv`
was not used.


## Task 6: validation protocol, tuning and experiment tracking

### Validation / CV protocol

- Reused the single ETA validation split from `src/features.py`:
  `eta_validation_split(train, test_size=0.2, random_state=42)` (80/20 random
  split, no stratification). Same rows as Tasks 3-5.
- Partition sizes: total train **9,568**; fitting partition **7,654**; validation
  partition **1,914**; held-out test **2,392** (read only for the single final
  evaluation).
- Task 6 tuning/CV was performed **within the 80% fitting partition only**
  (`KFold(n_splits=5, shuffle=True, random_state=42)`, scoring
  `neg_root_mean_squared_error`; reported as positive RMSE minutes). The 20%
  validation partition was reserved for model comparison (`val_rmse` from a model
  fit on the 80% fitting partition).
- `data/test.csv` was used **once**, only after the final model was selected by
  validation RMSE.
- No early stopping was used inside any cross-validated estimator. (XGBoost Task 5
  comparison/tuning candidates used plain XGBoost fits with no
  `early_stopping_rounds`; Task 5's early-stopping holdout fit remains a separate
  Task 5 result.)

### Search spaces and tuning

- **Ridge / Lasso / ElasticNet (exhaustive GridSearchCV, Task 4 methodology):**
  `alpha = np.logspace(-4, 2, 10)` (10 values) for all three; ElasticNet also
  `l1_ratio in {0.1, 0.5, 0.9}`. Total exhaustive candidates: Ridge 10, Lasso 10,
  ElasticNet 30 (50 total). Lasso/ElasticNet used `max_iter=100000`.
- **XGBoost (randomized search, 20 distinct sampled configurations,
  `random_state=42`):** `n_estimators` {100,200,300,500,800}, `max_depth`
  {3,4,5,6,8}, `learning_rate` {0.01,0.03,0.05,0.1}, `subsample`
  {0.7,0.8,0.9,1.0}, `colsample_bytree` {0.7,0.8,0.9,1.0}, `min_child_weight`
  {1,3,5,10}. Fixed for comparability: `objective='reg:squarederror'`,
  `eval_metric='rmse'`, `random_state=42`, `tree_method='hist'`, `n_jobs=1`.
  CPU-only, no nested parallelism (`n_jobs=1` in CV).
- **KNN:** odd k sweep 3..31 step 2 (15 candidates, Task 3 methodology) evaluated
  under the same Task 6 protocol; best by CV on fit partition was k=13, but model
  selection used validation RMSE.
- **Also compared (same protocol):** Linear Regression (Task 3 config), Random
  Forest (Task 5 config: n_estimators=200, min_samples_leaf=10, bootstrap=True,
  oob_score=False for CV comparability, random_state=42), XGBoost Task 5 config
  without early stopping.

### Model comparison (best validation RMSE per model family)

| Model | Best run | CV RMSE mean | CV RMSE std | Validation RMSE | Best hyperparameters (summary) |
| --- | --- | ---: | ---: | ---: | --- |
| Lasso | `lasso-gs-03` | 4.838810 | 0.109207 | 4.581025 | `alpha=0.002154434690031882` |
| ElasticNet | `elasticnet-gs-06` | 4.840105 | 0.109564 | 4.581675 | `alpha=0.00046415888336127773, l1_ratio=0.9` |
| Ridge | `ridge-gs-01` | 4.840511 | 0.109646 | 4.581705 | `alpha=0.0001` |
| LinearRegression | `cmp-linear-01` | 4.840511 | 0.109646 | 4.581705 | (none) |
| XGBoost (best tuned) | `xgb-rs-11` | 5.007526 | 0.113529 | 4.746123 | `n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9, min_child_weight=3` |
| RandomForest | `rf-cmp-01` | 5.460084 | 0.071636 | 5.166406 | `n_estimators=200, min_samples_leaf=10, bootstrap=True, random_state=42` |
| KNN | `knn-cv-09` | 7.245797 | 0.105603 | 7.049211 | `n_neighbors=9` |

### Final model selection

- **Selected model:** Lasso (`lasso-gs-03`, `alpha=0.002154434690031882`).
- **Selection rule:** lowest validation RMSE on the same 80/20 split (selection
  made before accessing `data/test.csv`). Tie-breaker would be lower CV RMSE mean.
- **Why:** Lasso had the best validation RMSE (4.581025 min), marginally better
  than ElasticNet/Ridge/Linear Regression and clearly better than tuned XGBoost,
  Random Forest, and KNN. It also keeps the regularised linear-family pipeline
  and showed stable CV (std 0.109207).

### Data version / experiment log

- `data_version` (SHA-256 of original `data/train.csv` bytes): `4492ba5574bcfd0f8540cc34d732dcbd7dcfe8293f82bfdc4157df09671a36f7` (same 64-char value in every row).
- Log: `experiments/experiment_log.csv` with required columns in required order.
- Rows: **89** total (88 non-FINAL + 1 FINAL), >=12. Includes 10 Ridge + 10 Lasso +
  30 ElasticNet + 15 KNN + 1 Linear Regression + 1 Random Forest + 1 XGBoost Task 5
  config + 20 XGBoost randomized-search configs.
- Checks: unique run IDs, valid JSON `params_json`, one FINAL row only, test
  metrics empty for all non-FINAL rows, non-empty test metrics only in FINAL,
  same data_version in every row, no baseline/RF test reporting figures stored as
  log test metrics. Rerun overwrites the same deterministic log structure (no
  duplicate IDs/FINAL rows).

### Final test evaluation (once)

The selected Lasso pipeline was refit on the **entire** `data/train.csv` (with
the frozen training frequency dictionary inside the FunctionTransformer), then
evaluated once on `data/test.csv`.

| Metric | Value |
| --- | ---: |
| Test RMSE | 4.914220 minutes |
| Test MAE | 3.543929 minutes |
| Test R? | 0.888985 |
| Baseline test RMSE (train-mean predictor) | 14.749624 minutes |
| RMSE reduction vs baseline | 66.68% |
| Assignment target (>=30% reduction) | **Met** |

The FINAL log row records the selected params, CV mean/std, validation RMSE from
the original 80% fitting-partition fit (not the refit), and the final test
RMSE/MAE/R?.

### Handoff for Tasks 7 and 8

Saved minimal reproducible handoff: `models/task6_eta_handoff.joblib` (not the
official Task 8 artefact). It contains the selected model/config metadata, data
version, split protocol, CV/validation selection metrics, baseline comparison,
the full-train refitted pipeline, test predictions, and test actuals. Task 7 can
use this for residual/segment analysis without reopening model selection or
re-evaluating test; Task 8 can reuse the selected config/pipeline for the
official `models/eta_pipeline.joblib` artefact.

**Purpose / retention:** `models/task6_eta_handoff.joblib` is an intermediate,
trusted-local synthetic-project artefact (model + experiment metadata only; no
secrets, credentials, or sensitive personal data). It is intentionally retained
for commit #5 because `scripts/partB_eta_residual_analysis.py`,
`scripts/partB_eta_save_model.py`, and the Task 6/7/8 tests load it.

**Regeneration (if needed, before Task 7/8):** run Task 6 first, then Task 7 and
Task 8. Do not rerun Task 6 after the final model is frozen unless you intend to
regenerate the handoff/log under the same documented protocol.

```powershell
.\.venv\Scripts\python.exe scripts\partB_eta_tuning.py
.\.venv\Scripts\python.exe scripts\partB_eta_residual_analysis.py
.\.venv\Scripts\python.exe scripts\partB_eta_save_model.py
```

### Verification performed for task 6

```powershell
.\.venv\Scripts\python.exe scripts\partB_eta_tuning.py
.\.venv\Scripts\python.exe tests\test_eta_tuning.py
.\.venv\Scripts\python.exe tests\test_features.py
.\.venv\Scripts\python.exe tests\test_eta_models.py
.\.venv\Scripts\python.exe tests\test_eta_regularisation.py
.\.venv\Scripts\python.exe tests\test_eta_tree_ensembles.py
```

Actual results: tuning script completed (89 log rows, selected Lasso, final test
RMSE 4.914220 / MAE 3.543929 / R? 0.888985, 66.68% improvement). `tests/test_eta_tuning.py`
passed (8/8). Existing tests passed: `test_features.py` (9/9), `test_eta_models.py`
(6/6), `test_eta_regularisation.py` (9/9), `test_eta_tree_ensembles.py` (8/8).

## Task 7: residual and segment analysis

### Methodology and alignment checks

- Source: frozen Task 6 handoff `models/task6_eta_handoff.joblib` (selected Lasso, alpha=0.002154434690031882, data_version `4492ba5574bcfd0f8540cc34d732dcbd7dcfe8293f82bfdc4157df09671a36f7`). No retraining, retuning, reselection, or repeated final test evaluation was performed.
- Alignment verified before analysis: handoff `test_actual` exactly matches `data/test.csv` `delivery_time_min` in row order; handoff `test_predictions` exactly matches predictions from the saved full-train pipeline called on `data/test.csv` in the same row order (max abs diff 0.0). Test row count is 2,392; prediction/actual lengths match and are finite.
- Final-metric reproduction check (from saved predictions): RMSE=4.914220, MAE=3.543929, R?=0.888985, matching the FINAL experiment-log row.
- Residual convention (assignment): `residual = actual_delivery_time_min - predicted_delivery_time_min`.
- Spread metric: sample standard deviation (`ddof=1`) for residual standard deviation.

### Overall residual statistics (test set)

| Metric | Value |
| --- | ---: |
| Test observations | 2392 |
| Mean residual (actual - predicted) | -0.034481 minutes |
| Residual std (ddof=1) | 4.915127 minutes |
| Overall RMSE | 4.914220 minutes |
| Overall MAE | 3.543929 minutes |

Mean residual is -0.034 minutes, indicating little systematic bias overall.

### City-level RMSE (test set)

| City | Orders (n) | RMSE (minutes) |
| --- | ---: | ---: |
| Bengaluru | 518 | 4.684911 |
| Delhi | 450 | 4.668593 |
| Hyderabad | 426 | 4.928153 |
| Mumbai | 525 | 4.805508 |
| Pune | 473 | 5.463406 |

City counts sum to 2392 (all 2,392 test orders). Highest city RMSE: **Pune** (5.463406 minutes).

### Distance-band analysis (test set)

Distance bands reuse `src/features.py` cut points (`DISTANCE_BAND_EDGES=[-inf, 2.0, 5.0, inf]`, `right=True`): short = `distance_km <= 2`; medium = `2 < distance_km <= 5`; long = `distance_km > 5`. Original `data/test.csv` `distance_km` values were used (not imputed). Rows with missing `distance_km` are excluded from the three bands and reported separately.

| Distance band | Boundaries | Orders (n) | RMSE (minutes) | Mean residual (minutes) | Residual std ddof=1 (minutes) |
| --- | --- | ---: | ---: | ---: | ---: |
| short | distance_km <= 2 | 540 | 3.517349 | -0.086928 | 3.519535 |
| medium | 2 < distance_km <= 5 | 1075 | 3.954897 | 0.045945 | 3.956471 |
| long | distance_km > 5 | 686 | 4.974406 | -0.021945 | 4.977987 |
| distance missing | distance_km is missing (excluded from short/medium/long) | 91 | 13.786374 | -0.767847 | 13.841236 |

The three distance bands and the missing-distance row are mutually exclusive and collectively cover all test orders (2392 total). Missing-distance count: **91** (assignment reference count was 91; actual count verified from `data/test.csv`).

### Error-spread interpretation

Residual standard deviation increases monotonically across distance bands (3.520 min for short, 3.956 min for medium, 4.978 min for long).
This means ETA uncertainty is not uniform: errors are tightest for short deliveries and larger for medium/long deliveries, with medium-distance orders showing the highest spread in this test set. Customer-facing ETAs should therefore be presented as ranges/buffers that widen for non-short trips (especially medium distances), rather than a single point estimate with uniform confidence. No statistically calibrated prediction interval is claimed because none was computed.

### Business interpretation

- A typical absolute ETA error is about **3.54 minutes** (MAE 3.54 minutes), and overall RMSE is about **4.91 minutes** (4.91 minutes), so most predictions are within roughly 5 minutes but larger misses occur.
- The mean residual is -0.034 minutes, indicating little systematic bias overall. The least reliable distance segment by RMSE is **long** (4.97 min RMSE; n=686); the least reliable city is **Pune** (5.46 min RMSE).

### Model limitations

1. Residual spread is higher for non-short deliveries (3.52 min short vs 3.96 min medium / 4.98 min long), so point ETAs are least reliable for medium-distance orders where RMSE is highest (4.97 minutes).
2. The model uses only available order/restaurant/context features and a frozen linear Lasso fit; it cannot capture unobserved real-time events (traffic incidents, rider reassignment, restaurant delays), and missing-distance rows (n=91) are a small but separate reliability case.

### Verification performed for task 7

```powershell
.\.venv\Scripts\python.exe scripts\partB_eta_residual_analysis.py
.\.venv\Scripts\python.exe tests\test_eta_residual_analysis.py
.\.venv\Scripts\python.exe tests\test_features.py
.\.venv\Scripts\python.exe tests\test_eta_models.py
.\.venv\Scripts\python.exe tests\test_eta_regularisation.py
.\.venv\Scripts\python.exe tests\test_eta_tree_ensembles.py
.\.venv\Scripts\python.exe tests\test_eta_tuning.py
```

Residual/sign convention, alignment, finite metrics, FINAL-metric reproduction, city grouping, distance-band boundaries/missing-row handling, no double counting/lost rows, and reproducibility were checked by `tests/test_eta_residual_analysis.py`; existing ETA/feature tests passed unchanged.
## Task 8: final model artefact

### Final model identity

- Selected model (frozen): **Lasso Regression** (`alpha=0.002154434690031882`), selected by lowest validation RMSE on the 80/20 split (Task 6). Validation RMSE 4.581025 min; test RMSE 4.914220 min; MAE 3.543929 min; R? 0.888985; 66.68% RMSE reduction vs baseline.
- Identity verified against `experiments/experiment_log.csv` FINAL row and training data hash `4492ba5574bcfd0f8540cc34d732dcbd7dcfe8293f82bfdc4157df09671a36f7` (`data/train.csv` SHA-256). The fitted full-train pipeline was extracted from trusted local `models/task6_eta_handoff.joblib` (not retrained/retuned/reselected).

### Saved artefact

| Item | Value |
| --- | --- |
| Model file path | `models/eta_pipeline.joblib` |
| Serialization method | `joblib.dump(pipeline, output_path, compress=3)` |
| Compression setting | `compress=3` |
| File size | 3,547 bytes (0.003383 MB) |
| SHA-256 (saved file) | `cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0` |
| Under 25 MB | Yes (3,547 bytes < 26,214,400 bytes) |

### Complete pipeline structure

Saved object is the fitted `sklearn.pipeline.Pipeline` itself (not the handoff dict):

1. `features` - `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` (imported from `src/features.py`), carrying the frozen training restaurant frequency dictionary computed from `data/train.csv` (240 restaurants); unseen restaurant IDs map to frequency 0.
2. `preprocess` - fitted `ColumnTransformer` (median impute + scale numeric; most-frequent impute + one-hot `drop="first"`, `handle_unknown="ignore"` for categoricals; leakage-prone columns excluded by feature design).
3. `model` - fitted `Lasso(alpha=0.002154434690031882, max_iter=100000)`.

The pipeline accepts raw test-order rows (including missing values handled by fitted preprocessing) and requires no refitting during inference.

### Five-row prediction verification (raw test rows, deterministic)

Rows selected deterministically as the first 5 `data/test.csv` rows with required raw model inputs present. Predictions match Task 6 handoff predictions and are identical before/after serialization.

| order_id | Actual delivery_time_min | Predicted delivery_time_min |
| --- | ---: | ---: |
| 100005 | 57.9 | 56.606254 |
| 100006 | 50.8 | 52.805447 |
| 100008 | 52.4 | 52.303422 |
| 100014 | 52.9 | 54.385272 |
| 100017 | 62.8 | 58.842018 |

### Serialization / load verification

- Reloaded `models/eta_pipeline.joblib` with `joblib.load()` successfully; structure, frozen `freq_counts`, and Lasso alpha verified.
- Predictions for the five rows are finite and match Task 6 handoff predictions.
- Max absolute prediction difference before vs after serialization: **0.0** (tolerance checked <= 1e-9).
- Fresh-process load verification (separate Python process, repository root): loaded artefact and predicted the same 5 rows successfully (`n=5 finite=True`).

### Security warning

Never load a joblib or pickle model file from an untrusted source, because deserialization can execute arbitrary code.

### Verification performed for task 8

```powershell
.\.venv\Scripts\python.exe scripts\partB_eta_save_model.py
.\.venv\Scripts\python.exe tests\test_eta_saved_model.py
.\.venv\Scripts\python.exe tests\test_features.py
.\.venv\Scripts\python.exe tests\test_eta_models.py
.\.venv\Scripts\python.exe tests\test_eta_regularisation.py
.\.venv\Scripts\python.exe tests\test_eta_tree_ensembles.py
.\.venv\Scripts\python.exe tests\test_eta_tuning.py
.\.venv\Scripts\python.exe tests\test_eta_residual_analysis.py
```

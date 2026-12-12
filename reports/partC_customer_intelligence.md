# Part C - Customer intelligence

## Task 1 - Customer segmentation

### Dataset and feature contract

- Source: `data/customers.csv` (1800 rows, 1800 unique `customer_id` values).
- Behavioural clustering features (only these four): `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`.
- Excluded from clustering: `customer_id` (identifier) and `city` (categorical/location field; not a behavioural intensity/frequency/value feature).
- Missing values in behavioural features: none. All behavioural feature values finite: True.

### Standardization (StandardScaler)

Features were standardized with `sklearn.preprocessing.StandardScaler` (fit on the four behavioural features). Standardization is required because K-Means uses Euclidean distance; unscaled `avg_order_value_inr` would dominate `promo_share`/`late_night_share`.

| Feature | Mean (scaled) | Population variance (scaled, ddof=0) | Sample variance (scaled, ddof=1) |
| --- | ---: | ---: | ---: |
| monthly_orders | -0.000000000000 | 1.000000000000 | 1.000555864369 |
| avg_order_value_inr | -0.000000000000 | 1.000000000000 | 1.000555864369 |
| promo_share | 0.000000000000 | 1.000000000000 | 1.000555864369 |
| late_night_share | -0.000000000000 | 1.000000000000 | 1.000555864369 |

Verification: max absolute scaled mean = `3.365209345753e-16` (near zero: True); max absolute population-variance deviation from 1 = `2.220446049250e-16` (near one: True).

### K-Means configuration

- Algorithm: `sklearn.cluster.KMeans` on standardized features.
- K range: 2 to 7 inclusive (6 configurations).
- Parameters: `n_init=10`, `random_state=42` (defaults otherwise).
- For each K, the script records WCSS as fitted `inertia_` (sum of squared Euclidean distances to the assigned cluster centre).

### K selection metrics (WCSS + Dunn index)

| K | WCSS (inertia_) | Dunn index | Min inter-cluster distance | Max intra-cluster distance | Clusters observed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3587.042519 | 0.174047724421 | 1.027620447823 | 5.904245236426 | 2 |
| 3 | 900.642647 | 0.334182493061 | 1.027620447823 | 3.075027774224 | 3 |
| 4 | 811.790502 | 0.010842120422 | 0.033339821428 | 3.075027774224 | 4 |
| 5 | 741.751326 | 0.013769650271 | 0.033339821428 | 2.421254045907 | 5 |
| 6 | 702.148664 | 0.028165402125 | 0.068195593851 | 2.421254045907 | 6 |
| 7 | 667.213076 | 0.028165402125 | 0.068195593851 | 2.421254045907 | 7 |

Successive WCSS reductions (supporting elbow evidence):

| Transition | Absolute WCSS reduction | Percent reduction |
| --- | ---: | ---: |
| K=2 -> K=3 | 2686.399872 | 74.891777% |
| K=3 -> K=4 | 88.852144 | 9.865416% |
| K=4 -> K=5 | 70.039176 | 8.627740% |
| K=5 -> K=6 | 39.602662 | 5.339075% |
| K=6 -> K=7 | 34.935589 | 4.975526% |

### Dunn index calculation method

- Euclidean pairwise distances were computed once on the standardized feature matrix using `scipy.spatial.distance.pdist`/`squareform` and reused for all six K configurations.
- Dunn index (direct definition): `min inter-cluster distance / max intra-cluster distance`.
- Inter-cluster distance (numerator): minimum Euclidean distance between any two points assigned to different clusters (checked across all cluster pairs).
- Intra-cluster distance (denominator): maximum Euclidean distance between any two points assigned to the same cluster (checked across all clusters; singleton clusters would be handled explicitly).
- No centroid-distance proxy and no silhouette-score substitution was used.

### Elbow interpretation and selected K

WCSS decreases as K increases for these fitted solutions, so the choice is based on diminishing returns (elbow) rather than the global minimum WCSS. Second-difference knee strength (larger = sharper WCSS elbow): K=3: 2597.547728, K=4: 18.812968, K=5: 30.436514, K=6: 4.667073.

- WCSS elbow (knee): K=3.
- Highest Dunn index: K=3 (0.334182493061).
- **Selected K = 3**.

WCSS successive reductions show diminishing returns after K=3 (second-difference knee strength 2597.5477, largest among interior K values). Dunn index is highest at K=3 (0.334182), indicating the best separation-to-compactness ratio among tested K values. Selected K=3 because both the WCSS elbow and the Dunn-index maximum agree.

### Reproducibility

```powershell
.\.venv\Scripts\python.exe scripts\partC_segmentation.py
.\.venv\Scripts\python.exe tests\test_segmentation.py
```

## Task 2 - Segment profiling and dimensionality reduction

### Selected model reuse

- Reused Task 1 contract: same four standardized behavioural features, KMeans `n_init=10`, `random_state=42`, selected `K=3`.
- Selected-model WCSS (inertia_) reproduced for K=3: `900.642647` (expected `900.642647`, within rounding tolerance).
- Row-to-cluster label alignment preserved from the fitted K=3 model on the original `data/customers.csv` row order.

### Segment profiles (original unscaled means)

| Cluster | Segment name | Customers | % customers | Mean monthly_orders | Mean avg_order_value_inr | Mean promo_share | Mean late_night_share | Recommended action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Late-night high-AOV convenience seekers | 338 | 18.78% | 5.075976 | 647.267929 | 0.150118 | 0.401598 | Run late-night premium combos and kitchen-prep SLA guarantees after 9 PM, with priority rider assignment to protect high-ticket convenience orders. |
| 1 | Low-frequency budget mainstream users | 842 | 46.78% | 3.063040 | 280.618480 | 0.100843 | 0.054454 | Use targeted reactivation nudges (small first-order-back coupon + curated low-AOV meal bundles) to lift monthly order frequency without heavy blanket discounts. |
| 2 | Promo-driven high-frequency regulars | 620 | 34.44% | 9.007887 | 421.313806 | 0.450790 | 0.097419 | Offer subscription/loyalty bundles and scheduled free-delivery windows to retain order frequency while shifting margin from broad promos to predictable repeat value. |

Count check: cluster sizes sum to 1800 (expected 1800). Means are computed from original unscaled customer values.

### PCA (fit on the same standardized feature matrix)

PCA was fit with `sklearn.decomposition.PCA(n_components=4, random_state=42)` on the same standardized 4-feature matrix used for clustering (no refit of K-Means).

| Component | Explained variance ratio | Cumulative explained variance |
| ---: | ---: | ---: |
| PC1 | 0.534105293222 | 0.534105293222 |
| PC2 | 0.404573495904 | 0.938678789125 |
| PC3 | 0.033699143225 | 0.972377932351 |
| PC4 | 0.027622067649 | 1.000000000000 |

- Total explained-variance ratio: `1.000000000000` (asserted equal to 1 within absolute tolerance 1e-06).
- Minimum components to retain >=95% variance: **3 components** (PC1-PC2 = 93.87%, PC1-PC3 = 97.24%).

### K-Means centroid projection (standardized space -> PCA space)

The three fitted K-Means centroids were projected with the same fitted `pca.transform()` (no K-Means refit on PCA coordinates). Centroid coordinates match the mean of transformed customer points per cluster within numerical tolerance.

| Cluster | Segment name | PC1 | PC2 |
| ---: | --- | ---: | ---: |
| 0 | Late-night high-AOV convenience seekers | 1.433959866151 | 2.230462750735 |
| 1 | Low-frequency budget mainstream users | -1.510578060601 | 0.039807225488 |
| 2 | Promo-driven high-frequency regulars | 1.269723052043 | -1.270022731628 |

### PCA limitations (grounded in results)

PC1 and PC2 explain only 93.87 percent of variance (53.41 percent + 40.46 percent), so the 2D projection omits 6.13 percent of behavioural variation and requires PC3 to reach 97.24 percent cumulative variance (>=95 percent). Because K-Means was fit in the full 4D standardized space (not refit on PCA coordinates), the PC1-PC2 centroid view is only an approximation: centroid PC1 spread is 2.945 units but separation on PC3/PC4 and within-cluster distances can be underrepresented.

### Reproducibility

```powershell
.\.venv\Scripts\python.exe scripts\partC_segmentation.py
.\.venv\Scripts\python.exe tests\test_segmentation.py
```

## Task 3 - Anomaly detection

### Dataset preparation

- Combined original cleaned `data/train.csv` and `data/test.csv` in memory (row-wise concat, no source-file modification, no separate pre-imputed split files used).
- Combined rows: **11960** (train=9568, test=2392). Unique `order_id` values: **11960**. Duplicate/overlapping IDs: **0**.
- Ground truth: `data/anomaly_truth.csv` has 120 rows / 120 unique IDs; all present in combined data: **True**.
- Median imputation used the combined cleaned dataset medians (no extreme-basket removal, no capping). Order IDs kept aligned with predictions.

| Feature | Missing before | Median used (combined) | Missing after |
| --- | ---: | ---: | ---: |
| distance_km | 479 | 3.550000 | 0 |
| prep_time_min | 360 | 18.200000 | 0 |
| rider_load | 359 | 2.000000 | 0 |
| items | 0 | 4.000000 | 0 |
| order_value_inr | 0 | 710.000000 | 0 |

### Method A - Z-score (order_value_inr only)

- Mean: `1019.227759197324`
- Population standard deviation (ddof=0): `2721.371323751646`
- Thresholds: flag if `abs(z_score) > 3` i.e. `order_value_inr < -7144.886212057615` or `order_value_inr > 9183.341730452265`.

### Method B - IQR (order_value_inr only)

- Q1: `405.000000000000`; Q3: `1064.000000000000`; IQR: `659.000000000000`
- Lower fence: `Q1 - 1.5*IQR = -583.500000000000`
- Upper fence: `Q3 + 1.5*IQR = 2052.500000000000`
- Rule: flag values strictly outside fences (`value < lower_fence` or `value > upper_fence`). Part A training-only fences were not reused.

### Method C - Isolation Forest

- Features (exact): `items, order_value_inr, distance_km, prep_time_min, rider_load`
- Excluded from inputs: IDs, targets/labels, audit flags, and `anomaly_truth.csv` labels.
- Configuration: `IsolationForest(n_estimators=100, contamination=0.01, random_state=42)`
- Prediction mapping: `fit_predict == -1` => anomaly flag.
- Same reusable feature preparation/model configuration is exposed for Task 4 sensitivity analysis.

### Evaluation against anomaly_truth.csv (by order_id)

| Method | Flagged count | True positives | False positives | False negatives | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Z-score (order_value_inr) | 120 | 120 | 0 | 0 | 1.000000000000 | 1.000000000000 | 1.000000000000 |
| IQR (order_value_inr) | 156 | 120 | 36 | 0 | 0.769230769231 | 1.000000000000 | 0.869565217391 |
| Isolation Forest (5 features) | 120 | 117 | 3 | 3 | 0.975000000000 | 0.975000000000 | 0.975000000000 |

Manual metric check: precision/recall/F1 were manually verified against `sklearn.metrics` (`precision_score`, `recall_score`, `f1_score`, `zero_division=0`) for all methods; all matched.

All 11,960 combined orders received a prediction from each method. Ground truth was used only for evaluation (not for threshold/model tuning).

### Reproducibility

```powershell
.\.venv\Scripts\python.exe scripts\partC_anomaly_detection.py
.\.venv\Scripts\python.exe tests\test_anomaly_detection.py
```

## Task 4 - Sensitivity and limits

### Isolation Forest contamination sensitivity

- Reused Task 3 combined median-imputed dataset (11960 cleaned orders), same order-ID alignment, same 120-ID truth evaluation, and exact 5 features: `items, order_value_inr, distance_km, prep_time_min, rider_load`.
- Fixed settings unchanged from Task 3 except contamination: `n_estimators=100, random_state=42`.
- No additional contamination candidates were run and ground truth was not used for tuning.

| Contamination | Flagged count | True positives | False positives | False negatives | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.005 | 60 | 60 | 0 | 60 | 1.000000000000 | 0.500000000000 | 0.666666666667 |
| 0.010 | 120 | 117 | 3 | 3 | 0.975000000000 | 0.975000000000 | 0.975000000000 |
| 0.020 | 240 | 120 | 120 | 0 | 0.500000000000 | 1.000000000000 | 0.666666666667 |

### 0.01 reproduction check

- Contamination 0.01 reproduces Task 3: Flagged=120, TP=117, FP=3, FN=3, Precision=0.975000000000, Recall=0.975000000000, F1=0.975000000000 (sklearn metric match=True).

### Deployment recommendation

Deploy Isolation Forest (contamination 0.01, seed 42) as the primary anomaly screen, with IQR as a transparent rule-based audit. On 11,960 combined cleaned orders (120 truth anomalies), IF flags 120 (TP 117, FP 3, FN 3; precision/recall/F1 0.975) while IQR flags 156 (TP 120, FP 36, FN 0; F1 0.8696) and Z-score flags 120 (TP 120, FP 0; F1 1.0). Strong skew and extreme values can inflate mean/std and mask Z-score outliers; Part A shows strong original skewness (10.577801), but observed Z-score masking is not present here (it still catches all 120). Perfect recovery of these synthetic injected anomalies does not prove real-world generalization, so monitor drift and review alerts.

Word count: 110

### Reproducibility

```powershell
.\.venv\Scripts\python.exe scripts\partC_anomaly_detection.py
.\.venv\Scripts\python.exe tests\test_anomaly_detection.py
```

## Task 5 - Item-based collaborative filtering

### Dataset and sparsity

- `data/interactions.csv` verified: 19694 rating rows, 2996 unique users, 80 unique restaurants, rating range 1-5, missing values 0, duplicate user-item pairs 0.
- Full user-restaurant matrix dimensions: **2996 users x 80 restaurants = 239680 possible interactions**.
- Observed ratings (unique user-item pairs): **19694**. Missing entries: **219986**.
- Sparsity = 1 - observed / (users * restaurants) = 1 - 19694 / 239680 = **0.917832109479** (91.783211%).
- `interactions.user_id` was not joined to `customers.customer_id` (different identifier spaces).

### Split and evaluation protocol

- Individual ratings held out with `train_test_split(test_size=0.2, random_state=42, shuffle=True)` on the original input order (no pre-sort).
- Split sizes: train=15755 ratings (79.9990%), test=3939 ratings (20.0010%). Index overlap=0; train+test index union covers all rows=True.
- User-restaurant matrix built from training ratings only. User means and global training mean computed from training ratings only. Similarities fit on training only and used for both RMSE calculations.
- Each user's mean was subtracted from that user's observed training ratings (mean-centering). Unrated entries were represented as 0 in the centered matrix, with a separate observed-rating mask retained; missing ratings were not treated as actual zero-star ratings.
- Item-item cosine similarity computed between centered restaurant columns (`sklearn.metrics.pairwise.cosine_similarity` on item vectors).

### Prediction rule (exact)

- For user *u* and target restaurant *i*: consider restaurants rated by *u* in training excluding *i*; keep strictly positive cosine similarities; select at most 10 neighbours by descending similarity, tie-broken by smaller `restaurant_id`.
- Predict `user_mean_u + sum(sim(i,j) * (r_u,j - user_mean_u)) / sum(abs(sim(i,j)))` over selected neighbours.
- Fallbacks: if no positive-similarity neighbour exists, return the user's training mean; if the user has no training ratings, return the global training mean.
- No rating clipping, no similarity shrinkage, no tuning, no alternative model.

### Held-out RMSE comparison

| Predictor | RMSE |
| --- | ---: |
| Global training-mean baseline | 1.175104761817 |
| Item-based collaborative filtering | 1.005450194171 |

- Absolute RMSE improvement (global - item-based): **0.169654567646** (14.437399% relative to global baseline). Item-based below global mean: **True**.
- Interpretation: the matrix is very sparse (only 8.217290% of user-restaurant pairs observed), so most users rate few restaurants and collaborative signal is limited; still, positive item-item cosine neighbours from co-rated patterns provide person-specific signal beyond one global average, yielding a lower RMSE.

### Final top-5 recommendations (refit on all ratings)

- After evaluation, user means and item-item similarities were refit on ALL ratings in `interactions.csv`. Recommendations exclude every restaurant already rated by that user anywhere in the original dataset. Ranking: predicted rating rounded to 6 decimals descending, tie-broken by smaller `restaurant_id`.

#### User 1

| Rank | Restaurant ID | Predicted rating (6 dp) |
| ---: | ---: | ---: |
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

#### User 2

| Rank | Restaurant ID | Predicted rating (6 dp) |
| ---: | ---: | ---: |
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

#### User 3

| Rank | Restaurant ID | Predicted rating (6 dp) |
| ---: | ---: | ---: |
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

### Reproducibility

```powershell
.\.venv\Scripts\python.exe scripts\partC_recommender.py
.\.venv\Scripts\python.exe tests\test_recommender.py
```

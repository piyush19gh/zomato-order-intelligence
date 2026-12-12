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

# Part A Data Audit

Cleaning applied to `data/orders.csv`, loaded with:

```python
pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
```

Missing cells are counted across `distance_km`, `prep_time_min`,
`rider_load` and `weather`.

| Stage | Rows | Missing cells |
| --- | ---: | ---: |
| Raw | 12,400 | 1,245 |
| After step 1 | 12,000 | 1,200 |
| After step 2 | 12,000 | 1,440 |
| After step 3 | 12,000 | 1,440 |
| After step 4 | 11,960 | 1,437 |

## Train/test split, outlier flagging and imputation

Split on the cleaned orders with `train_test_split(test_size=0.2, random_state=42, stratify=cleaned["cancelled"])`. The split was created **before** any outlier fence, imputation value or exploratory statistic was computed.

| Dataset | Rows | Cancellation rate |
| --- | ---: | ---: |
| Training (80%) | 9,568 | 0.0654 |
| Test (20%) | 2,392 | 0.0656 |
| Overall (cleaned) | 11,960 | 0.0655 |

### Outlier flagging (`order_value_inr`)

The fences were computed from the **training set only** and applied unchanged to both sets. All flagged rows are retained; none were removed or capped.

| Statistic | Value (INR) |
| --- | ---: |
| Q1 | 404.00 |
| Q3 | 1,066.00 |
| IQR (Q3 - Q1) | 662.00 |
| Lower fence (Q1 - 1.5 * IQR) | -589.00 |
| Upper fence (Q3 + 1.5 * IQR) | 2,059.00 |

| Dataset | Flagged rows |
| --- | ---: |
| Training | 124 |
| Test | 30 |

### Training-only imputation

| Column | Value learned from the training set |
| --- | ---: |
| distance_km (median) | 3.5600 |
| prep_time_min (median) | 18.2000 |
| rider_load (median) | 2.0000 |
| weather (mode) | clear |

| Dataset | Missing cells before | Missing cells after |
| --- | ---: | ---: |
| Training | 1,148 | 0 |
| Test | 289 | 0 |

All medians and the weather mode were learned from the training set only; no statistic was computed from the test set. `data/train.csv` and `data/test.csv` keep their original missing values, while `data/train_imputed.csv` and `data/test_imputed.csv` contain no missing values.

_Missing cells are counted across `distance_km`, `prep_time_min`, `rider_load` and `weather`._

## Part A Task 6 - Merge and pandas analysis

This section uses the imputed training split only: `data/train_imputed.csv` (not the raw orders file and not the test set). All merges are left joins that keep every training order row.

### Merge details

| Merge | Left | Right | Key | Indicator | Unmatched left rows | Rows after merge |
| --- | --- | --- | --- | --- | ---: | ---: |
| 1. restaurants | train_imputed (9,568) | restaurants (240) | restaurant_id | _merge_restaurant | 0 | 9,568 |
| 2. customers | merge 1 result (9,568) | customers (1,800, city dropped before merge) | customer_id | _merge_customer | 0 | 9,568 |

Assertions: both merges have zero `left_only` rows and the final merged row count remains 9,568 (the original imputed training row count).

### Mean delivery time, order count and cancellation rate by city and weather

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
| --- | --- | ---: | ---: | ---: |
| Bengaluru | clear | 51.6830 | 1,332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1,304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1,249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1,502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1,372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### Percentage of orders with delivery_time_min > 60 by city

| city | pct_delivery_over_60_min |
| --- | ---: |
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

_All statistics above are computed from the merged imputed training data only._


## Part A Task 7 - NumPy parity exercise

Methodology: the same imputed training data as Task 6 is used. The `delivery_time_min`, `city` and `weather` columns are converted to NumPy arrays, and every result below is computed with Boolean masks and array operations only. No pandas `groupby` is used for the NumPy results and no Python loop runs over individual rows (loops are over the five cities and three weather categories only). The pandas Task 6 tables are used only as the reference for comparison.

City ordering (rows): `Bengaluru`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`.

Weather ordering (columns): `clear`, `rain`, `heavy_rain`.

### NumPy per-city percentage of orders with delivery_time_min > 60

| city | numpy_pct_delivery_over_60_min |
| --- | ---: |
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

### NumPy 5 x 3 mean delivery-time matrix (rows = cities, columns = weather)

| city | clear | rain | heavy_rain |
| --- | ---: | ---: | ---: |
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

### Parity against the pandas Task 6 results

| Calculation | Max absolute difference | Tolerance | Result |
| --- | ---: | ---: | --- |
| Per-city percentage above 60 | 0.000e+00 | 1e-06 | PASS |
| 5 x 3 mean delivery-time matrix | 1.421e-14 | 1e-06 | PASS |

Both comparisons use `np.testing.assert_allclose(..., rtol=0, atol=1e-6)` and pass.

## Part A Task 8 - Exploratory data analysis

All skewness and correlation statistics below use the imputed training set (`data/train_imputed.csv`) only; the test set was not used. The data-quality counts use the original raw `data/orders.csv`. No hypothesis test is performed here (that is Task 9).

### Skewness before and after the log1p transform

Transformation: `np.log1p(x) = log(1 + x)`, applied to the positive columns `delivery_time_min` and `order_value_inr`. Skewness is pandas' `Series.skew()` (bias-corrected sample skewness).

| Feature | Original skewness | After log1p skewness | Interpretation |
| --- | ---: | ---: | --- |
| delivery_time_min | 0.717260 | -0.073006 | Mild right skew; log1p removes almost all of it. |
| order_value_inr | 10.577801 | 0.674052 | Strong right skew; log1p greatly reduces it but some remains. |

### Features most correlated with delivery_time_min

Method: Pearson correlation on the numeric training columns. Excluded from the candidates: identifier columns `order_id`, `customer_id`, `restaurant_id` and the target `delivery_time_min`. Non-numeric columns excluded because Pearson needs numeric inputs: `order_ts`, `city`, `weather`, `payment_mode`. The remaining numeric candidates were: `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`, `cancelled`, `refund_issued`, `is_value_outlier`.

| Rank | Feature | Pearson coefficient |
| ---: | --- | ---: |
| 1 | distance_km | 0.782005 |
| 2 | prep_time_min | 0.370282 |
| 3 | rider_load | 0.191450 |

Positive coefficients mean the feature rises with delivery time; negative coefficients mean it falls.

### Data-quality table (original raw data)

Counts are taken on the original `data/orders.csv` (12,400 raw rows, including the 400 exact duplicates that Step 1 removes) loaded with `pd.read_csv(..., keep_default_na=False, na_values=[""])`. Affected rows are distinct rows per dimension (the union of that dimension's defects); sub-defect counts and their overlaps are shown so overlapping defects are not double-counted. Missing cells (1,245) are cells, not rows, and are reported separately from affected rows.

| Dimension | Concrete defect found | Affected rows (raw) | Cleaning step (Task 2) |
| --- | --- | ---: | --- |
| Accuracy | Impossible values: 25 rows with items == 0 and 15 rows with negative distance_km (overlap 0). | 40 | Step 4: remove rows with items == 0 or negative distance_km. |
| Completeness | 1210 rows with missing distance_km/prep_time_min/rider_load (1245 missing cells in total) and 246 rows with the text 'NA' in weather (overlap 24). | 1,432 | Step 2: convert the text 'NA' in weather to a true missing value; genuine missing cells are retained through cleaning and imputed later in Task 5. |
| Consistency | 2484 rows use the dd/mm/yyyy HH:MM date format, 1481 rows have city case/whitespace/'Bangalore' variants, and 1254 rows store order_value_inr as text (date∩city 280, date∩value 238, city∩value 153, all three 26). | 4,574 | Step 2: city whitespace/case and Bangalore->Bengaluru; Step 3: parse both date formats and convert order_value_inr text to float. |
| Timeliness | None found: 0 timestamps outside 2026-01-01 to 2026-04-30 and 0 in the future. | 0 | N/A: no rows required fixing (Step 3 parses both timestamp formats). |

_Every figure above is derived from the raw or training-only data; the test set was never used._

## Part A Task 9 - Hypothesis testing

All four tests use the imputed training set (`data/train_imputed.csv`) only; the test set was not used. Significance level alpha = 0.05 for every test. Random samples use `random_state=42`.

### Test 1 - Weather and delivery time (clear vs rain)

**H0:** mean delivery times for clear and rain weather are equal.  
**H1:** mean delivery times for clear and rain weather differ.

Reproducible sample of 500 clear-weather and 500 rain-weather orders.

#### Shapiro-Wilk normality tests

| Group | n | Shapiro-Wilk W | p-value | Looks normal at 0.05? |
| --- | ---: | ---: | ---: | --- |
| clear | 500 | 0.965707 | 2.070e-09 | No |
| rain | 500 | 0.982990 | 1.376e-05 | No |

Both samples are non-normal (both Shapiro-Wilk p-values < 0.05), so the normality assumption for a t-test is not met.

**Selected test:** Mann-Whitney U test.

| Symbol | Statistic | p-value | alpha | Decision |
| --- | ---: | ---: | ---: | --- |
| U | 94353.000000 | 1.933e-11 | 0.05 | Reject H0 |

Business interpretation: clear and rain orders have significantly different delivery times, so weather should be factored into ETA planning.

### Test 2 - Delivery time across five cities

**H0:** the delivery-time distribution is equal across Bengaluru, Delhi, Hyderabad, Mumbai and Pune.  
**H1:** at least one city has a different delivery-time distribution.

Because Test 1 rejected normality, Kruskal-Wallis is used instead of one-way ANOVA.

| City | Orders |
| --- | ---: |
| Bengaluru | 1,892 |
| Delhi | 1,862 |
| Hyderabad | 1,733 |
| Mumbai | 2,119 |
| Pune | 1,962 |

**Selected test:** Kruskal-Wallis H test.

| Symbol | Statistic | p-value | alpha | Decision |
| --- | ---: | ---: | ---: | --- |
| H | 2.993592 | 0.558898 | 0.05 | Fail to reject H0 |

Business interpretation: delivery time does not differ significantly across the five cities, so a single city-wide ETA policy is defensible.

### Test 3 - Payment mode and cancellation (chi-square)

**H0:** payment_mode and cancelled are independent.  
**H1:** payment_mode and cancelled are associated.

#### Observed frequencies

| payment_mode \ cancelled | 0 | 1 |
| --- | ---: | ---: |
| upi | 4,653 | 245 |
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| wallet | 874 | 38 |

#### Expected frequencies

| payment_mode \ cancelled | 0 | 1 |
| --- | ---: | ---: |
| upi | 4,577.54 | 320.46 |
| card | 1,810.27 | 126.73 |
| cod | 1,701.86 | 119.14 |
| wallet | 852.33 | 59.67 |

| Chi-square | Degrees of freedom | p-value | alpha | Decision |
| ---: | ---: | ---: | ---: | --- |
| 182.224912 | 3 | 2.917e-39 | 0.05 | Reject H0 |

Business interpretation: payment mode and cancellation are statistically associated; cod has the highest cancellation share (13.6%).

Important: a statistically significant association does **not** prove that payment mode causes cancellation; other factors (for example distance, rider load or weather) may explain the relationship.

### Test 4 - 95% confidence interval for mean delivery time

Formula used exactly as specified: `mean +/- 1.96 * s / sqrt(n)`.

| Quantity | Value |
| --- | ---: |
| Sample mean (minutes) | 53.916607 |
| Sample standard deviation s (minutes) | 14.557477 |
| Sample size n | 9,568 |
| Margin of error | 0.291697 |
| Lower 95% confidence limit | 53.624911 |
| Upper 95% confidence limit | 54.208304 |

Interpretation: if we repeated this sampling procedure many times, about 95% of the intervals built as mean +/- 1.96 * s / sqrt(n) would contain the true population mean delivery time.

### Statistical error definitions for Test 1

- **Type I error:** rejecting H0 and concluding that clear and rain delivery times differ when they are actually equal.
- **Type II error:** failing to reject H0 and concluding that clear and rain delivery times do not differ when they actually do.

"""Part A Task 6 and Task 7: merge, pandas analysis and NumPy parity.

Run from the repository root::

    PYTHONPATH=. python scripts/partA_merge_analysis.py

This script uses the imputed training data (data/train_imputed.csv) produced by
Part A Task 5. Task 6 performs two left joins (restaurants, then customers) and
computes two pandas aggregation tables. Task 7 recomputes the same two tables
with NumPy Boolean masks (no pandas groupby, no Python loops over rows) and
asserts parity with the pandas results to within 1e-6.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Resolve paths relative to the repository root so the script can be run from
# anywhere, and make ``import src`` work without relying on PYTHONPATH.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

random.seed(42)
np.random.seed(42)

TRAIN_IMPUTED_PATH = REPO_ROOT / "data" / "train_imputed.csv"
RESTAURANTS_PATH = REPO_ROOT / "data" / "restaurants.csv"
CUSTOMERS_PATH = REPO_ROOT / "data" / "customers.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partA_data_audit.md"

EXPECTED_TRAIN_ROWS = 9_568
# Required ordering for the NumPy parity exercise.
CITY_ORDER = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
WEATHER_ORDER = ["clear", "rain", "heavy_rain"]
CANONICAL_CITIES = list(CITY_ORDER)
EXPECTED_WEATHER = ["clear", "heavy_rain", "rain"]
PARITY_TOLERANCE = 1e-6
REPORT_MARKER = "## Part A Task 6 - Merge and pandas analysis"
TASK7_MARKER = "## Part A Task 7 - NumPy parity exercise"


def check(condition: bool, message: str) -> None:
    """Fail loudly with a plain assert, then print a PASS line."""
    assert condition, f"FAILED: {message}"
    print(f"PASS - {message}")


def merge_training_data(
    train: pd.DataFrame, restaurants: pd.DataFrame, customers: pd.DataFrame
) -> pd.DataFrame:
    """Left-join restaurants then customers onto the imputed training orders."""
    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        indicator="_merge_restaurant",
    )

    # Avoid a duplicate city column: orders already carry the canonical city.
    customers_for_merge = customers.drop(columns=["city"])
    merged = merged.merge(
        customers_for_merge,
        on="customer_id",
        how="left",
        validate="many_to_one",
        indicator="_merge_customer",
    )
    return merged


def build_city_weather_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Mean delivery time, order count and cancellation rate by city/weather."""
    table = (
        merged.groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
        .sort_values(["city", "weather"])
        .reset_index(drop=True)
    )
    return table


def build_late_delivery_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Percentage of orders with delivery_time_min > 60, grouped by city."""
    table = (
        merged.groupby("city", as_index=False)
        .agg(
            pct_delivery_over_60_min=(
                "delivery_time_min",
                lambda values: float((values > 60).mean() * 100),
            )
        )
        .sort_values("city")
        .reset_index(drop=True)
    )
    return table


def numpy_late_percentages(
    city: np.ndarray, delivery_time: np.ndarray
) -> np.ndarray:
    """
    Percentage of orders with delivery time > 60 per city, using NumPy masks.

    Loops over the five cities only (never over rows). Returns values in
    ``CITY_ORDER`` order.
    """
    percentages = np.empty(len(CITY_ORDER), dtype=float)
    for index, city_name in enumerate(CITY_ORDER):
        city_mask = city == city_name
        assert city_mask.any(), f"city {city_name!r} is missing from the data"
        percentages[index] = float((delivery_time[city_mask] > 60).mean() * 100.0)
    return percentages


def numpy_mean_delivery_matrix(
    city: np.ndarray, weather: np.ndarray, delivery_time: np.ndarray
) -> np.ndarray:
    """
    Mean delivery time as a (5, 3) matrix, using NumPy Boolean masks.

    Rows follow ``CITY_ORDER`` and columns follow ``WEATHER_ORDER``. Loops over
    the 5 x 3 category combinations only (never over rows).
    """
    matrix = np.empty((len(CITY_ORDER), len(WEATHER_ORDER)), dtype=float)
    for row_index, city_name in enumerate(CITY_ORDER):
        for col_index, weather_name in enumerate(WEATHER_ORDER):
            mask = (city == city_name) & (weather == weather_name)
            assert mask.any(), (
                f"group {city_name!r}/{weather_name!r} is missing from the data"
            )
            matrix[row_index, col_index] = float(delivery_time[mask].mean())
    return matrix


def pandas_reference_arrays(
    city_weather_table: pd.DataFrame, late_delivery_table: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Return the Task 6 pandas results as arrays in the required ordering."""
    pandas_percentages = (
        late_delivery_table.set_index("city")
        .loc[CITY_ORDER, "pct_delivery_over_60_min"]
        .to_numpy(dtype=float)
    )
    pandas_matrix = (
        city_weather_table.pivot(
            index="city", columns="weather", values="mean_delivery_time_min"
        )
        .loc[CITY_ORDER, WEATHER_ORDER]
        .to_numpy(dtype=float)
    )
    return pandas_percentages, pandas_matrix


def dataframe_to_markdown(table: pd.DataFrame, float_columns: list[str]) -> str:
    """Render a small DataFrame as a Markdown table."""
    headers = list(table.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---" if c in float_columns else "---" for c in headers]) + " |",
    ]
    # right-align numeric columns for readability
    align_line = []
    for col in headers:
        align_line.append("---:" if pd.api.types.is_numeric_dtype(table[col]) else "---")
    lines[1] = "| " + " | ".join(align_line) + " |"

    for _, row in table.iterrows():
        cells = []
        for col in headers:
            value = row[col]
            if col in float_columns:
                cells.append(f"{float(value):.4f}")
            elif isinstance(value, (int, np.integer)):
                cells.append(f"{int(value):,}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report_section(
    train_rows: int,
    restaurant_rows: int,
    customer_rows: int,
    merged_rows: int,
    unmatched_restaurant: int,
    unmatched_customer: int,
    city_weather_table: pd.DataFrame,
    late_delivery_table: pd.DataFrame,
) -> str:
    """Build the Markdown section for Task 6."""
    city_weather_md = dataframe_to_markdown(
        city_weather_table,
        float_columns=["mean_delivery_time_min", "cancellation_rate"],
    )
    late_delivery_md = dataframe_to_markdown(
        late_delivery_table,
        float_columns=["pct_delivery_over_60_min"],
    )

    lines = [
        REPORT_MARKER,
        "",
        "This section uses the imputed training split only: "
        "`data/train_imputed.csv` (not the raw orders file and not the test set). "
        "All merges are left joins that keep every training order row.",
        "",
        "### Merge details",
        "",
        "| Merge | Left | Right | Key | Indicator | Unmatched left rows | Rows after merge |",
        "| --- | --- | --- | --- | --- | ---: | ---: |",
        (
            f"| 1. restaurants | train_imputed ({train_rows:,}) | "
            f"restaurants ({restaurant_rows:,}) | restaurant_id | _merge_restaurant | "
            f"{unmatched_restaurant:,} | {merged_rows:,} |"
        ),
        (
            f"| 2. customers | merge 1 result ({merged_rows:,}) | "
            f"customers ({customer_rows:,}, city dropped before merge) | customer_id | "
            f"_merge_customer | {unmatched_customer:,} | {merged_rows:,} |"
        ),
        "",
        "Assertions: both merges have zero `left_only` rows and the final merged "
        "row count remains 9,568 (the original imputed training row count).",
        "",
        "### Mean delivery time, order count and cancellation rate by city and weather",
        "",
        city_weather_md,
        "",
        "### Percentage of orders with delivery_time_min > 60 by city",
        "",
        late_delivery_md,
        "",
        "_All statistics above are computed from the merged imputed training data only._",
        "",
    ]
    return "\n".join(lines)


def build_task7_report_section(
    numpy_percentages: np.ndarray,
    numpy_matrix: np.ndarray,
    max_diff_percentages: float,
    max_diff_matrix: float,
) -> str:
    """Build the Markdown section for the Task 7 NumPy parity exercise."""
    percentage_display = pd.DataFrame(
        {
            "city": CITY_ORDER,
            "numpy_pct_delivery_over_60_min": numpy_percentages,
        }
    )
    matrix_display = pd.DataFrame({"city": CITY_ORDER})
    for col_index, weather_name in enumerate(WEATHER_ORDER):
        matrix_display[weather_name] = numpy_matrix[:, col_index]

    percentage_md = dataframe_to_markdown(
        percentage_display, float_columns=["numpy_pct_delivery_over_60_min"]
    )
    matrix_md = dataframe_to_markdown(matrix_display, float_columns=WEATHER_ORDER)

    lines = [
        TASK7_MARKER,
        "",
        "Methodology: the same imputed training data as Task 6 is used. The "
        "`delivery_time_min`, `city` and `weather` columns are converted to "
        "NumPy arrays, and every result below is computed with Boolean masks and "
        "array operations only. No pandas `groupby` is used for the NumPy "
        "results and no Python loop runs over individual rows (loops are over "
        "the five cities and three weather categories only). The pandas Task 6 "
        "tables are used only as the reference for comparison.",
        "",
        "City ordering (rows): `" + "`, `".join(CITY_ORDER) + "`.",
        "",
        "Weather ordering (columns): `" + "`, `".join(WEATHER_ORDER) + "`.",
        "",
        "### NumPy per-city percentage of orders with delivery_time_min > 60",
        "",
        percentage_md,
        "",
        "### NumPy 5 x 3 mean delivery-time matrix (rows = cities, columns = weather)",
        "",
        matrix_md,
        "",
        "### Parity against the pandas Task 6 results",
        "",
        "| Calculation | Max absolute difference | Tolerance | Result |",
        "| --- | ---: | ---: | --- |",
        (
            f"| Per-city percentage above 60 | {max_diff_percentages:.3e} | "
            f"{PARITY_TOLERANCE:.0e} | PASS |"
        ),
        (
            f"| 5 x 3 mean delivery-time matrix | {max_diff_matrix:.3e} | "
            f"{PARITY_TOLERANCE:.0e} | PASS |"
        ),
        "",
        "Both comparisons use "
        "`np.testing.assert_allclose(..., rtol=0, atol=1e-6)` and pass.",
        "",
    ]
    return "\n".join(lines)


def update_report(section: str) -> None:
    """Append the Task 6/7 sections to the audit report without duplicating."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
    else:
        existing = "# Part A Data Audit\n"

    if REPORT_MARKER in existing:
        prefix = existing.split(REPORT_MARKER, 1)[0].rstrip()
    else:
        prefix = existing.rstrip()

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(f"{prefix}\n\n{section}", encoding="utf-8")


def main() -> None:
    print(f"Repository root: {REPO_ROOT}")
    print(f"Loading: {TRAIN_IMPUTED_PATH.relative_to(REPO_ROOT)}")
    print(f"Loading: {RESTAURANTS_PATH.relative_to(REPO_ROOT)}")
    print(f"Loading: {CUSTOMERS_PATH.relative_to(REPO_ROOT)}")

    train = pd.read_csv(TRAIN_IMPUTED_PATH)
    restaurants = pd.read_csv(RESTAURANTS_PATH)
    customers = pd.read_csv(CUSTOMERS_PATH)

    train_before = train.copy(deep=True)
    restaurants_before = restaurants.copy(deep=True)
    customers_before = customers.copy(deep=True)

    merged = merge_training_data(train, restaurants, customers)

    unmatched_restaurant = int((merged["_merge_restaurant"] == "left_only").sum())
    unmatched_customer = int((merged["_merge_customer"] == "left_only").sum())

    city_weather_table = build_city_weather_table(merged)
    late_delivery_table = build_late_delivery_table(merged)

    # --- Task 7: recompute both tables with NumPy Boolean masks --------------
    city_array = merged["city"].to_numpy()
    weather_array = merged["weather"].to_numpy()
    delivery_array = merged["delivery_time_min"].to_numpy(dtype=float)
    numpy_percentages = numpy_late_percentages(city_array, delivery_array)
    numpy_matrix = numpy_mean_delivery_matrix(city_array, weather_array, delivery_array)
    pandas_percentages, pandas_matrix = pandas_reference_arrays(
        city_weather_table, late_delivery_table
    )

    print("\nMerge checks:")
    check(
        unmatched_restaurant == 0,
        f"first merge has zero unmatched restaurant rows (left_only={unmatched_restaurant})",
    )
    check(
        unmatched_customer == 0,
        f"second merge has zero unmatched customer rows (left_only={unmatched_customer})",
    )
    check(
        len(merged) == EXPECTED_TRAIN_ROWS,
        f"final merged row count is {EXPECTED_TRAIN_ROWS:,}",
    )
    check(
        merged["order_id"].nunique() == len(train),
        "no duplicate order IDs were introduced",
    )
    check(
        set(merged["city"].unique()) == set(CANONICAL_CITIES),
        f"exactly five canonical cities are present: {sorted(merged['city'].unique())}",
    )
    check(
        set(city_weather_table["city"]) == set(CANONICAL_CITIES)
        and set(city_weather_table["weather"]) == set(EXPECTED_WEATHER)
        and len(city_weather_table) == len(CANONICAL_CITIES) * len(EXPECTED_WEATHER),
        "city/weather table contains all 5 cities x 3 weather groups",
    )
    check(
        set(late_delivery_table["city"]) == set(CANONICAL_CITIES)
        and len(late_delivery_table) == len(CANONICAL_CITIES),
        "per-city late-delivery table contains all 5 cities",
    )
    check(train.equals(train_before), "train_imputed.csv data was not modified")
    check(restaurants.equals(restaurants_before), "restaurants.csv data was not modified")
    check(customers.equals(customers_before), "customers.csv data was not modified")

    print("\nTable: mean delivery time, order count and cancellation rate by city and weather")
    print(city_weather_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nTable: percentage of orders with delivery_time_min > 60 by city")
    print(late_delivery_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # --- Task 7 parity checks ------------------------------------------------
    print("\nNumPy parity checks:")
    check(len(numpy_percentages) == len(CITY_ORDER), "five city percentages were calculated")
    check(numpy_matrix.shape == (len(CITY_ORDER), len(WEATHER_ORDER)), "NumPy matrix shape is (5, 3)")
    check(
        set(city_array) == set(CITY_ORDER) and set(weather_array) == set(WEATHER_ORDER),
        "all expected city and weather categories are represented",
    )

    np.testing.assert_allclose(
        numpy_percentages, pandas_percentages, rtol=0, atol=PARITY_TOLERANCE
    )
    max_diff_percentages = float(np.max(np.abs(numpy_percentages - pandas_percentages)))
    print(
        f"PASS - per-city percentages match pandas "
        f"(max abs diff={max_diff_percentages:.3e} <= {PARITY_TOLERANCE:.0e})"
    )

    np.testing.assert_allclose(
        numpy_matrix, pandas_matrix, rtol=0, atol=PARITY_TOLERANCE
    )
    max_diff_matrix = float(np.max(np.abs(numpy_matrix - pandas_matrix)))
    print(
        f"PASS - 5x3 mean matrix matches pandas "
        f"(max abs diff={max_diff_matrix:.3e} <= {PARITY_TOLERANCE:.0e})"
    )

    print("\nNumPy per-city percentage of orders with delivery_time_min > 60:")
    for city_name, percentage in zip(CITY_ORDER, numpy_percentages):
        print(f"  {city_name:<10} {percentage:.4f}")

    print("\nNumPy 5 x 3 mean delivery-time matrix (rows = cities, columns = clear/rain/heavy_rain):")
    header = "  " + " " * 10 + "".join(f"{name:>12}" for name in WEATHER_ORDER)
    print(header)
    for city_name, row in zip(CITY_ORDER, numpy_matrix):
        values = "".join(f"{value:>12.4f}" for value in row)
        print(f"  {city_name:<10}{values}")

    task6_section = build_report_section(
        train_rows=len(train),
        restaurant_rows=len(restaurants),
        customer_rows=len(customers),
        merged_rows=len(merged),
        unmatched_restaurant=unmatched_restaurant,
        unmatched_customer=unmatched_customer,
        city_weather_table=city_weather_table,
        late_delivery_table=late_delivery_table,
    )
    task7_section = build_task7_report_section(
        numpy_percentages=numpy_percentages,
        numpy_matrix=numpy_matrix,
        max_diff_percentages=max_diff_percentages,
        max_diff_matrix=max_diff_matrix,
    )
    update_report(f"{task6_section}\n\n{task7_section}")
    print(f"\nUpdated audit report: {REPORT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

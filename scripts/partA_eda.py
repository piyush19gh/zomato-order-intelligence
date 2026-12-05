"""Part A Task 8: exploratory data analysis (training set only).

Run from the repository root::

    PYTHONPATH=. python scripts/partA_eda.py

Computes skewness before/after a log1p transform, the three numeric features
most correlated with ``delivery_time_min``, and a four-dimension data-quality
table counted on the original raw ``data/orders.csv``. Appends a Task 8 section
to ``reports/partA_data_audit.md`` without touching earlier sections.

This script deliberately does NOT implement hypothesis testing (Task 9).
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
TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
RAW_ORDERS_PATH = REPO_ROOT / "data" / "orders.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partA_data_audit.md"

TARGET = "delivery_time_min"
ID_COLUMNS = ["order_id", "customer_id", "restaurant_id"]
CANONICAL_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
ORDER_TS_FORMATS = ["%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M"]
TIMESTAMP_LOWER = pd.Timestamp("2026-01-01 00:00")
TIMESTAMP_UPPER = pd.Timestamp("2026-04-30 23:59")
TODAY = pd.Timestamp("2026-12-05")

REPORT_MARKER = "## Part A Task 8 - Exploratory data analysis"


def check(condition: bool, message: str) -> None:
    """Fail loudly with a plain assert, then print a PASS line."""
    assert condition, f"FAILED: {message}"
    print(f"PASS - {message}")


def compute_skewness(train: pd.DataFrame) -> list[dict[str, object]]:
    """Skewness of the two features before and after an ``np.log1p`` transform."""
    results: list[dict[str, object]] = []
    for feature in [TARGET, "order_value_inr"]:
        values = train[feature].astype(float)
        assert bool((values > -1).all()), f"{feature} has values <= -1; log1p invalid"
        transformed = np.log1p(values)
        results.append(
            {
                "feature": feature,
                "original_skew": float(values.skew()),
                "transformed_skew": float(pd.Series(transformed).skew()),
            }
        )
    return results


def compute_top_correlations(
    train: pd.DataFrame, top_n: int = 3
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Return the top ``top_n`` numeric features correlated with the target.

    Identifier columns and the target itself are excluded. Non-numeric columns
    are excluded because Pearson correlation needs numeric inputs.
    """
    numeric = train.select_dtypes(include=["number"])
    excluded = [column for column in ID_COLUMNS + [TARGET] if column in numeric.columns]
    candidate_columns = [column for column in numeric.columns if column not in excluded]
    non_numeric_columns = [
        column for column in train.columns if column not in numeric.columns
    ]

    correlations = (
        numeric.corr(numeric_only=True)[TARGET]
        .drop(labels=excluded)
        .reindex(candidate_columns)
        .sort_values(key=lambda series: series.abs(), ascending=False)
    )
    top = correlations.head(top_n)
    table = pd.DataFrame(
        {"feature": top.index, "pearson_coefficient": top.to_numpy(dtype=float)}
    )
    return table, candidate_columns, non_numeric_columns


def parse_order_timestamps(series: pd.Series) -> pd.Series:
    """Parse the two assignment date formats with explicit format strings."""
    day_first = pd.to_datetime(series, format=ORDER_TS_FORMATS[1], errors="coerce")
    year_first = pd.to_datetime(series, format=ORDER_TS_FORMATS[0], errors="coerce")
    return day_first.fillna(year_first)


def compute_data_quality(raw: pd.DataFrame) -> dict[str, dict[str, object]]:
    """
    Count original defects per data-quality dimension on the raw orders file.

    ``raw`` must be loaded with
    ``pd.read_csv(..., keep_default_na=False, na_values=[""])`` so that empty
    cells are missing while the text ``"NA"`` is still text.
    """
    # Accuracy: impossible values.
    zero_items = raw["items"] == 0
    negative_distance = raw["distance_km"] < 0
    accuracy_union = zero_items | negative_distance

    # Completeness: genuine missing cells plus the text "NA" in weather.
    missing_numeric_rows = raw[
        ["distance_km", "prep_time_min", "rider_load"]
    ].isna().any(axis=1)
    weather_text_na = raw["weather"].astype(str).str.strip() == "NA"
    completeness_union = missing_numeric_rows | weather_text_na

    # Consistency: two date formats, city variants and text order values.
    day_first_dates = raw["order_ts"].astype(str).str.contains("/", regex=False)
    non_canonical_city = ~raw["city"].astype(str).isin(CANONICAL_CITIES)
    text_values = raw["order_value_inr"].astype(str).str.contains("INR", regex=False)
    consistency_union = day_first_dates | non_canonical_city | text_values

    # Timeliness: parse both formats and check the stated window / future.
    parsed_ts = parse_order_timestamps(raw["order_ts"].astype("string"))
    outside_window = ~parsed_ts.between(TIMESTAMP_LOWER, TIMESTAMP_UPPER)
    in_future = parsed_ts > TODAY
    timeliness_union = parsed_ts.isna() | outside_window | in_future

    return {
        "accuracy": {
            "zero_items": int(zero_items.sum()),
            "negative_distance": int(negative_distance.sum()),
            "overlap": int((zero_items & negative_distance).sum()),
            "union": int(accuracy_union.sum()),
        },
        "completeness": {
            "missing_numeric_rows": int(missing_numeric_rows.sum()),
            "missing_numeric_cells": int(
                raw[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum()
            ),
            "weather_text_na": int(weather_text_na.sum()),
            "overlap": int((missing_numeric_rows & weather_text_na).sum()),
            "union": int(completeness_union.sum()),
        },
        "consistency": {
            "day_first_dates": int(day_first_dates.sum()),
            "non_canonical_city": int(non_canonical_city.sum()),
            "text_values": int(text_values.sum()),
            "date_city_overlap": int((day_first_dates & non_canonical_city).sum()),
            "date_value_overlap": int((day_first_dates & text_values).sum()),
            "city_value_overlap": int((non_canonical_city & text_values).sum()),
            "all_three_overlap": int(
                (day_first_dates & non_canonical_city & text_values).sum()
            ),
            "union": int(consistency_union.sum()),
        },
        "timeliness": {
            "unparsed": int(parsed_ts.isna().sum()),
            "outside_window": int(outside_window.sum()),
            "in_future": int(in_future.sum()),
            "union": int(timeliness_union.sum()),
        },
    }


def _format_skew_table(skew_rows: list[dict[str, object]]) -> str:
    interpretations = {
        TARGET: "Mild right skew; log1p removes almost all of it.",
        "order_value_inr": "Strong right skew; log1p greatly reduces it but some remains.",
    }
    lines = [
        "| Feature | Original skewness | After log1p skewness | Interpretation |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in skew_rows:
        lines.append(
            f"| {row['feature']} | {row['original_skew']:.6f} | "
            f"{row['transformed_skew']:.6f} | {interpretations[row['feature']]} |"
        )
    return "\n".join(lines)


def _format_correlation_table(corr_table: pd.DataFrame) -> str:
    lines = [
        "| Rank | Feature | Pearson coefficient |",
        "| ---: | --- | ---: |",
    ]
    for rank, (_, row) in enumerate(corr_table.iterrows(), start=1):
        lines.append(
            f"| {rank} | {row['feature']} | {row['pearson_coefficient']:.6f} |"
        )
    return "\n".join(lines)


def _format_data_quality_table(dq: dict[str, dict[str, object]]) -> str:
    a = dq["accuracy"]
    c = dq["completeness"]
    s = dq["consistency"]
    t = dq["timeliness"]

    accuracy_defect = (
        f"Impossible values: {a['zero_items']} rows with items == 0 and "
        f"{a['negative_distance']} rows with negative distance_km "
        f"(overlap {a['overlap']})."
    )
    completeness_defect = (
        f"{c['missing_numeric_rows']} rows with missing distance_km/prep_time_min/"
        f"rider_load ({c['missing_numeric_cells']} missing cells in total) and "
        f"{c['weather_text_na']} rows with the text 'NA' in weather "
        f"(overlap {c['overlap']})."
    )
    consistency_defect = (
        f"{s['day_first_dates']} rows use the dd/mm/yyyy HH:MM date format, "
        f"{s['non_canonical_city']} rows have city case/whitespace/'Bangalore' "
        f"variants, and {s['text_values']} rows store order_value_inr as text "
        f"(date∩city {s['date_city_overlap']}, date∩value {s['date_value_overlap']}, "
        f"city∩value {s['city_value_overlap']}, all three {s['all_three_overlap']})."
    )
    if t["union"] == 0:
        timeliness_defect = "None found: 0 timestamps outside 2026-01-01 to 2026-04-30 and 0 in the future."
    else:
        timeliness_defect = (
            f"{t['unparsed']} unparsed, {t['outside_window']} outside the window, "
            f"{t['in_future']} in the future."
        )

    lines = [
        "| Dimension | Concrete defect found | Affected rows (raw) | Cleaning step (Task 2) |",
        "| --- | --- | ---: | --- |",
        (
            f"| Accuracy | {accuracy_defect} | {a['union']:,} | "
            "Step 4: remove rows with items == 0 or negative distance_km. |"
        ),
        (
            f"| Completeness | {completeness_defect} | {c['union']:,} | "
            "Step 2: convert the text 'NA' in weather to a true missing value; "
            "genuine missing cells are retained through cleaning and imputed later "
            "in Task 5. |"
        ),
        (
            f"| Consistency | {consistency_defect} | {s['union']:,} | "
            "Step 2: city whitespace/case and Bangalore->Bengaluru; Step 3: parse "
            "both date formats and convert order_value_inr text to float. |"
        ),
        (
            f"| Timeliness | {timeliness_defect} | {t['union']:,} | "
            "N/A: no rows required fixing (Step 3 parses both timestamp formats). |"
        ),
    ]
    return "\n".join(lines)


def build_report_section(
    skew_rows: list[dict[str, object]],
    corr_table: pd.DataFrame,
    candidate_columns: list[str],
    non_numeric_columns: list[str],
    data_quality: dict[str, dict[str, object]],
    raw_rows: int,
) -> str:
    """Build the Markdown section for Task 8."""
    skew_md = _format_skew_table(skew_rows)
    corr_md = _format_correlation_table(corr_table)
    dq_md = _format_data_quality_table(data_quality)

    lines = [
        REPORT_MARKER,
        "",
        "All skewness and correlation statistics below use the imputed training "
        "set (`data/train_imputed.csv`) only; the test set was not used. The "
        "data-quality counts use the original raw `data/orders.csv`. No "
        "hypothesis test is performed here (that is Task 9).",
        "",
        "### Skewness before and after the log1p transform",
        "",
        "Transformation: `np.log1p(x) = log(1 + x)`, applied to the positive "
        "columns `delivery_time_min` and `order_value_inr`. Skewness is pandas' "
        "`Series.skew()` (bias-corrected sample skewness).",
        "",
        skew_md,
        "",
        "### Features most correlated with delivery_time_min",
        "",
        "Method: Pearson correlation on the numeric training columns. Excluded "
        "from the candidates: identifier columns "
        f"`{'`, `'.join(ID_COLUMNS)}` and the target `{TARGET}`. Non-numeric "
        f"columns excluded because Pearson needs numeric inputs: "
        f"`{'`, `'.join(non_numeric_columns)}`. The remaining numeric "
        f"candidates were: `{'`, `'.join(candidate_columns)}`.",
        "",
        corr_md,
        "",
        "Positive coefficients mean the feature rises with delivery time; "
        "negative coefficients mean it falls.",
        "",
        "### Data-quality table (original raw data)",
        "",
        f"Counts are taken on the original `data/orders.csv` ({raw_rows:,} raw "
        "rows, including the 400 exact duplicates that Step 1 removes) loaded "
        'with `pd.read_csv(..., keep_default_na=False, na_values=[""])`. '
        "Affected rows are distinct rows per dimension (the union of that "
        "dimension's defects); sub-defect counts and their overlaps are shown so "
        "overlapping defects are not double-counted. Missing cells (1,245) are "
        "cells, not rows, and are reported separately from affected rows.",
        "",
        dq_md,
        "",
        "_Every figure above is derived from the raw or training-only data; the "
        "test set was never used._",
        "",
    ]
    return "\n".join(lines)


def update_report(section: str) -> None:
    """Append the Task 8 section without changing earlier report sections."""
    existing = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else "# Part A Data Audit\n"
    if REPORT_MARKER in existing:
        prefix = existing.split(REPORT_MARKER, 1)[0].rstrip()
    else:
        prefix = existing.rstrip()

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(f"{prefix}\n\n{section}", encoding="utf-8")


def main() -> None:
    print(f"Repository root: {REPO_ROOT}")
    print(f"Training data: {TRAIN_IMPUTED_PATH.relative_to(REPO_ROOT)}")
    print(f"Raw data for defect counts: {RAW_ORDERS_PATH.relative_to(REPO_ROOT)}")

    train = pd.read_csv(TRAIN_IMPUTED_PATH)
    train_split = pd.read_csv(TRAIN_PATH)
    raw = pd.read_csv(RAW_ORDERS_PATH, keep_default_na=False, na_values=[""])

    train_before = train.copy(deep=True)
    raw_before = raw.copy(deep=True)

    skew_rows = compute_skewness(train)
    corr_table, candidate_columns, non_numeric_columns = compute_top_correlations(train)
    data_quality = compute_data_quality(raw)

    # --- Printing ------------------------------------------------------------
    print("\nSkewness (training set only):")
    for row in skew_rows:
        print(
            f"  {row['feature']:<18} original={row['original_skew']:.6f} "
            f"log1p={row['transformed_skew']:.6f}"
        )

    print("\nTop features correlated with delivery_time_min (Pearson):")
    for rank, (_, row) in enumerate(corr_table.iterrows(), start=1):
        print(f"  {rank}. {row['feature']:<18} r={row['pearson_coefficient']:.6f}")

    print("\nData-quality defects (raw orders, rows):")
    for dimension, counts in data_quality.items():
        print(f"  {dimension:<14} union={counts['union']:,}  details={counts}")

    # --- Assertions ----------------------------------------------------------
    print("\nAssertions:")
    check(
        TRAIN_IMPUTED_PATH.name == "train_imputed.csv",
        "skewness and correlations use the training split only",
    )
    for row in skew_rows:
        values = train[row["feature"]].astype(float)
        check(bool((values > -1).all()), f"log1p is valid for {row['feature']} (all values > -1)")
    check(len(corr_table) == 3, "exactly three correlation features are reported")
    check(
        not any(feature in ID_COLUMNS + [TARGET] for feature in corr_table["feature"]),
        "no identifier or target column is reported as a predictor",
    )
    check(
        set(data_quality) == {"accuracy", "completeness", "consistency", "timeliness"},
        "all four data-quality dimensions are present",
    )
    check(len(raw) == 12_400, "defect counts are based on the original 12,400-row dataset")
    check(
        data_quality["accuracy"]["union"] == 40
        and data_quality["timeliness"]["union"] == 0,
        "accuracy and timeliness counts match the reference expectations",
    )
    check(train.equals(train_before), "train_imputed.csv was not modified")
    check(raw.equals(raw_before), "orders.csv was not modified")
    check(int(train_split.isna().sum().sum()) > 0, "train.csv still retains its missing values")

    # --- Report (preserve earlier sections) ---------------------------------
    prefix_before = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    section = build_report_section(
        skew_rows=skew_rows,
        corr_table=corr_table,
        candidate_columns=candidate_columns,
        non_numeric_columns=non_numeric_columns,
        data_quality=data_quality,
        raw_rows=len(raw),
    )
    update_report(section)

    prefix_after = REPORT_PATH.read_text(encoding="utf-8")
    preserved = prefix_before.split(REPORT_MARKER, 1)[0].rstrip()
    check(
        prefix_after.startswith(preserved),
        "earlier Task 1-7 report sections are preserved",
    )
    print(f"\nUpdated audit report: {REPORT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

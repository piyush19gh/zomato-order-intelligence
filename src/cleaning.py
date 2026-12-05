"""
Cleaning helpers for the Zomato Order Intelligence project.

This module keeps the Part A cleaning logic small and readable.
Each function does one clear job so the notebook or a test script
can call them in the required order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


MISSING_COUNT_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CANONICAL_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
ORDER_TS_FORMATS = ["%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M"]


def count_missing_cells(df: pd.DataFrame) -> int:
    """Count missing cells across the four columns tracked in the assignment."""
    return int(df[MISSING_COUNT_COLUMNS].isna().sum().sum())


def _remove_exact_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Step 1: remove exact duplicate rows and keep the first occurrence."""
    return df.drop_duplicates(keep="first")


def _standardise_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Step 2: clean text columns and standardise key fields."""
    cleaned = df.copy()

    # Strip whitespace from text columns.
    text_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column_name in text_columns:
        cleaned[column_name] = cleaned[column_name].str.strip()

    # Standardise city names.
    cleaned["city"] = cleaned["city"].str.title()
    cleaned["city"] = cleaned["city"].replace({"Bangalore": "Bengaluru"})

    # Replace the weather text "NA" with a real missing value.
    cleaned["weather"] = cleaned["weather"].replace({"NA": np.nan})

    return cleaned


def _parse_order_timestamps(order_ts: pd.Series) -> pd.Series:
    """Parse order timestamps using the two allowed explicit formats only."""
    parsed_day_first = pd.to_datetime(order_ts, format=ORDER_TS_FORMATS[1], errors="coerce")
    parsed_year_first = pd.to_datetime(order_ts, format=ORDER_TS_FORMATS[0], errors="coerce")

    # Use the day-first format first, then fill remaining values from year-first.
    parsed_ts = parsed_day_first.fillna(parsed_year_first)
    return parsed_ts


def _correct_types(df: pd.DataFrame) -> pd.DataFrame:
    """Step 3: convert order_value_inr to float and parse order_ts."""
    cleaned = df.copy()

    # Convert values like "INR 1,240" to numeric floats.
    order_values = cleaned["order_value_inr"].astype("string")
    order_values = order_values.str.replace("INR", "", regex=False)
    order_values = order_values.str.replace(",", "", regex=False)
    order_values = order_values.str.strip()
    cleaned["order_value_inr"] = pd.to_numeric(order_values, errors="raise").astype("float64")

    # Parse timestamps using only the two explicit formats from the assignment.
    cleaned["order_ts"] = _parse_order_timestamps(cleaned["order_ts"].astype("string"))

    return cleaned


def _remove_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Step 4: remove rows with zero items or negative distance."""
    cleaned = df.copy()

    valid_items = cleaned["items"] != 0
    valid_distance = ~(cleaned["distance_km"] < 0)
    cleaned = cleaned[valid_items & valid_distance]

    return cleaned


def clean_orders_with_audit(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """
    Clean the orders dataset and record an audit row after each cleaning step.

    The cleaning operations are exactly those of ``clean_orders``. Returns the
    cleaned DataFrame together with a list of
    ``{"stage", "rows", "missing_cells"}`` records for the raw input and each
    of the four cleaning steps. ``missing_cells`` is counted across
    ``distance_km``, ``prep_time_min``, ``rider_load`` and ``weather``.
    """
    audit_rows: list[dict[str, object]] = []

    def record(stage: str, frame: pd.DataFrame) -> pd.DataFrame:
        audit_rows.append(
            {
                "stage": stage,
                "rows": int(len(frame)),
                "missing_cells": count_missing_cells(frame),
            }
        )
        return frame

    cleaned = df.copy()
    record("Raw", cleaned)

    # Step 1: remove exact duplicate rows, keeping the first occurrence.
    cleaned = record("After step 1", _remove_exact_duplicate_rows(cleaned))

    # Step 2: standardise strings.
    cleaned = record("After step 2", _standardise_strings(cleaned))

    # Step 3: correct types.
    cleaned = record("After step 3", _correct_types(cleaned))

    # Step 4: remove impossible rows.
    cleaned = record("After step 4", _remove_invalid_rows(cleaned))

    cleaned = cleaned.reset_index(drop=True)
    return cleaned, audit_rows


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the orders dataset using the four assignment steps in order.

    Steps:
    1. Remove exact duplicate rows, keeping the first occurrence.
    2. Standardise strings (strip whitespace, title-case city, map Bangalore
       to Bengaluru, replace weather "NA" with missing).
    3. Correct types (order_value_inr to float, order_ts parsed with two
       explicit formats only).
    4. Remove rows where items == 0 or distance_km is negative.

    The original DataFrame is not modified.
    """
    cleaned, _audit_rows = clean_orders_with_audit(df)
    return cleaned


def compute_iqr_fences(
    df: pd.DataFrame, column: str = "order_value_inr"
) -> dict[str, float]:
    """
    Return the IQR fences for ``column`` computed from the supplied DataFrame.

    Call this with the training set only. The returned dictionary holds
    ``q1``, ``q3``, ``iqr``, ``lower`` and ``upper``.
    """
    q1 = float(df[column].quantile(0.25))
    q3 = float(df[column].quantile(0.75))
    iqr = q3 - q1
    return {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": q1 - 1.5 * iqr,
        "upper": q3 + 1.5 * iqr,
    }


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Add ``is_value_outlier`` to both sets using IQR fences from the training set.

    The fences are computed on ``train["order_value_inr"]`` only and applied to
    both train and test, so no test statistic influences the flag. Rows are
    never removed or capped: the returned frames keep every row. The original
    inputs are not modified.
    """
    train_flagged = train.copy()
    test_flagged = test.copy()

    fences = compute_iqr_fences(train_flagged)
    lower_fence = fences["lower"]
    upper_fence = fences["upper"]

    def flag(series: pd.Series) -> pd.Series:
        return ((series < lower_fence) | (series > upper_fence)).astype("int64")

    train_flagged["is_value_outlier"] = flag(train_flagged["order_value_inr"])
    test_flagged["is_value_outlier"] = flag(test_flagged["order_value_inr"])
    return train_flagged, test_flagged


def compute_imputation_values(
    train: pd.DataFrame, weather_column: str = "weather"
) -> tuple[dict[str, float], str]:
    """
    Return training-only imputation values: numeric medians and weather mode.

    Medians are computed for every numeric column in ``train``. Call this with
    the training set only; the returned values are then applied unchanged to
    both train and test.
    """
    numeric_columns = train.select_dtypes(include=["number"]).columns
    medians = {column: float(train[column].median()) for column in numeric_columns}
    weather_mode = str(train[weather_column].mode().iloc[0])
    return medians, weather_mode


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Impute missing values using statistics learned from the training set only.

    Numeric columns are filled with their training median and ``weather`` with
    its training mode. Only columns that actually contain missing values are
    filled. The original inputs are not modified and the returned frames are
    asserted to contain zero missing values.
    """
    train_imputed = train.copy()
    test_imputed = test.copy()

    medians, weather_mode = compute_imputation_values(train_imputed)

    for column in train_imputed.select_dtypes(include=["number"]).columns:
        if train_imputed[column].isna().any() or test_imputed[column].isna().any():
            train_imputed[column] = train_imputed[column].fillna(medians[column])
            test_imputed[column] = test_imputed[column].fillna(medians[column])

    if train_imputed["weather"].isna().any() or test_imputed["weather"].isna().any():
        train_imputed["weather"] = train_imputed["weather"].fillna(weather_mode)
        test_imputed["weather"] = test_imputed["weather"].fillna(weather_mode)

    assert int(train_imputed.isna().sum().sum()) == 0, "training set still has missing values"
    assert int(test_imputed.isna().sum().sum()) == 0, "test set still has missing values"
    return train_imputed, test_imputed

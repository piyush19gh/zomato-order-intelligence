"""Part A: stratified split, IQR outlier flagging and training-only imputation.

Run from the repository root::

    PYTHONPATH=. python scripts/partA_split_outliers_impute.py

(or on Windows PowerShell: ``$env:PYTHONPATH="."; python scripts/partA_split_outliers_impute.py``)

The split is created before any outlier fence, imputation value or exploratory
statistic is computed. Every statistic (IQR fences, medians, weather mode) is
learned from the training set only and applied unchanged to the test set.
"""

from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Resolve paths relative to the repository root so the script can be run from
# anywhere, and make ``import src`` work without relying on PYTHONPATH.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cleaning import (  # noqa: E402  (import after sys.path setup)
    clean_orders,
    compute_imputation_values,
    compute_iqr_fences,
    count_missing_cells,
    flag_outliers,
    impute_train_test,
)

random.seed(42)
np.random.seed(42)

DATA_PATH = REPO_ROOT / "data" / "orders.csv"
TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
TRAIN_IMPUTED_PATH = REPO_ROOT / "data" / "train_imputed.csv"
TEST_IMPUTED_PATH = REPO_ROOT / "data" / "test_imputed.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partA_data_audit.md"

EXPECTED_TRAIN_ROWS = 9_568
EXPECTED_TEST_ROWS = 2_392
RANDOM_STATE = 42
TEST_SIZE = 0.2

REPORT_MARKER = "## Train/test split, outlier flagging and imputation"


def check(condition: bool, message: str) -> None:
    """Fail loudly with a plain assert, then print a PASS line."""
    assert condition, f"FAILED: {message}"
    print(f"PASS - {message}")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report_section(
    train: pd.DataFrame,
    test: pd.DataFrame,
    fences: dict[str, float],
    train_flags: int,
    test_flags: int,
    medians: dict[str, float],
    weather_mode: str,
    missing_before: dict[str, int],
    missing_after: dict[str, int],
    overall_cancel_rate: float,
) -> str:
    """Build the Markdown section for the split, flags and imputation."""
    train_cancel_rate = float(train["cancelled"].mean())
    test_cancel_rate = float(test["cancelled"].mean())

    used_medians = {
        column: value
        for column, value in medians.items()
        if column in {"distance_km", "prep_time_min", "rider_load"}
    }

    lines = [
        REPORT_MARKER,
        "",
        "Split on the cleaned orders with "
        '`train_test_split(test_size=0.2, random_state=42, '
        'stratify=cleaned["cancelled"])`. The split was created **before** any '
        "outlier fence, imputation value or exploratory statistic was computed.",
        "",
        "| Dataset | Rows | Cancellation rate |",
        "| --- | ---: | ---: |",
        f"| Training (80%) | {len(train):,} | {train_cancel_rate:.4f} |",
        f"| Test (20%) | {len(test):,} | {test_cancel_rate:.4f} |",
        f"| Overall (cleaned) | {len(train) + len(test):,} | {overall_cancel_rate:.4f} |",
        "",
        "### Outlier flagging (`order_value_inr`)",
        "",
        "The fences were computed from the **training set only** and applied "
        "unchanged to both sets. All flagged rows are retained; none were "
        "removed or capped.",
        "",
        "| Statistic | Value (INR) |",
        "| --- | ---: |",
        f"| Q1 | {fences['q1']:,.2f} |",
        f"| Q3 | {fences['q3']:,.2f} |",
        f"| IQR (Q3 - Q1) | {fences['iqr']:,.2f} |",
        f"| Lower fence (Q1 - 1.5 * IQR) | {fences['lower']:,.2f} |",
        f"| Upper fence (Q3 + 1.5 * IQR) | {fences['upper']:,.2f} |",
        "",
        "| Dataset | Flagged rows |",
        "| --- | ---: |",
        f"| Training | {train_flags:,} |",
        f"| Test | {test_flags:,} |",
        "",
        "### Training-only imputation",
        "",
        "| Column | Value learned from the training set |",
        "| --- | ---: |",
        f"| distance_km (median) | {used_medians['distance_km']:,.4f} |",
        f"| prep_time_min (median) | {used_medians['prep_time_min']:,.4f} |",
        f"| rider_load (median) | {used_medians['rider_load']:,.4f} |",
        f"| weather (mode) | {weather_mode} |",
        "",
        "| Dataset | Missing cells before | Missing cells after |",
        "| --- | ---: | ---: |",
        f"| Training | {missing_before['train']:,} | {missing_after['train']:,} |",
        f"| Test | {missing_before['test']:,} | {missing_after['test']:,} |",
        "",
        "All medians and the weather mode were learned from the training set "
        "only; no statistic was computed from the test set. "
        "`data/train.csv` and `data/test.csv` keep their original missing "
        "values, while `data/train_imputed.csv` and `data/test_imputed.csv` "
        "contain no missing values.",
        "",
        f"_Missing cells are counted across `distance_km`, `prep_time_min`, "
        f"`rider_load` and `weather`._",
        "",
    ]
    return "\n".join(lines)


def update_report(section: str) -> None:
    """Append the split section to the audit report without duplicating it."""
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
    print(f"Loading: {DATA_PATH.relative_to(REPO_ROOT)}")

    # --- Clean ---------------------------------------------------------------
    raw = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])
    cleaned = clean_orders(raw)
    print(f"Cleaned rows: {len(cleaned):,}")

    # --- Split (before any statistic is computed) ----------------------------
    train, test = train_test_split(
        cleaned,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=cleaned["cancelled"],
    )
    train = train.sort_values("order_id").reset_index(drop=True)
    test = test.sort_values("order_id").reset_index(drop=True)

    # --- Outlier flagging (training-only fences) -----------------------------
    fences = compute_iqr_fences(train)
    train_flagged, test_flagged = flag_outliers(train, test)
    train_flag_count = int(train_flagged["is_value_outlier"].sum())
    test_flag_count = int(test_flagged["is_value_outlier"].sum())

    # --- Save split files (flagged, still containing missing values) ---------
    train_flagged.to_csv(TRAIN_PATH, index=False)
    test_flagged.to_csv(TEST_PATH, index=False)

    # --- Training-only imputation -------------------------------------------
    medians, weather_mode = compute_imputation_values(train_flagged)
    missing_before = {
        "train": count_missing_cells(train_flagged),
        "test": count_missing_cells(test_flagged),
    }
    train_imputed, test_imputed = impute_train_test(train_flagged, test_flagged)
    missing_after = {
        "train": count_missing_cells(train_imputed),
        "test": count_missing_cells(test_imputed),
    }

    train_imputed.to_csv(TRAIN_IMPUTED_PATH, index=False)
    test_imputed.to_csv(TEST_IMPUTED_PATH, index=False)

    # --- Verification --------------------------------------------------------
    overall_cancel_rate = float(cleaned["cancelled"].mean())
    train_cancel = int(train["cancelled"].sum())
    test_cancel = int(test["cancelled"].sum())

    print("\nSplit:")
    print(
        f"  train={len(train):,} rows (cancelled {train_cancel:,}, "
        f"{train['cancelled'].mean():.4f})"
    )
    print(
        f"  test ={len(test):,} rows (cancelled {test_cancel:,}, "
        f"{test['cancelled'].mean():.4f})"
    )
    print(f"  overall cancel rate={overall_cancel_rate:.4f}")

    print("\nOutlier flags (order_value_inr):")
    print(
        f"  Q1={fences['q1']:.2f} Q3={fences['q3']:.2f} IQR={fences['iqr']:.2f} "
        f"lower={fences['lower']:.2f} upper={fences['upper']:.2f}"
    )
    print(f"  train flagged={train_flag_count:,} | test flagged={test_flag_count:,}")

    print("\nImputation values (learned from training only):")
    for column in ["distance_km", "prep_time_min", "rider_load"]:
        print(f"  {column} median={medians[column]:.4f}")
    print(f"  weather mode={weather_mode}")
    print(
        f"  missing before: train={missing_before['train']:,} "
        f"test={missing_before['test']:,}"
    )
    print(
        f"  missing after:  train={missing_after['train']:,} "
        f"test={missing_after['test']:,}"
    )

    print("\nAssertions:")

    # 1) Sizes.
    check(len(train) == EXPECTED_TRAIN_ROWS, f"training rows = {EXPECTED_TRAIN_ROWS:,}")
    check(len(test) == EXPECTED_TEST_ROWS, f"test rows = {EXPECTED_TEST_ROWS:,}")

    # 2) Stratification.
    check(
        abs(float(train["cancelled"].mean()) - overall_cancel_rate) < 0.01
        and abs(float(test["cancelled"].mean()) - overall_cancel_rate) < 0.01,
        "stratification preserves the cancellation distribution",
    )
    check(
        train_cancel + test_cancel == int(cleaned["cancelled"].sum()),
        "cancelled counts sum to the cleaned totals",
    )

    # 3) No ID overlap.
    train_ids = set(train["order_id"])
    test_ids = set(test["order_id"])
    check(train_ids.isdisjoint(test_ids), "no order_id overlap between train and test")

    # 4) No rows lost.
    check(
        len(train) + len(test) == len(cleaned),
        "no rows lost in the split",
    )
    check(
        train_ids | test_ids == set(cleaned["order_id"]),
        "train and test order_ids cover every cleaned order exactly once",
    )

    # 5) Outlier flag present.
    check(
        "is_value_outlier" in train_flagged.columns
        and "is_value_outlier" in test_flagged.columns,
        "both splits contain is_value_outlier",
    )

    # 6) Fences from training data only; flags follow the training rule.
    expected_train_flag = (
        (train["order_value_inr"] < fences["lower"])
        | (train["order_value_inr"] > fences["upper"])
    ).astype("int64")
    expected_test_flag = (
        (test["order_value_inr"] < fences["lower"])
        | (test["order_value_inr"] > fences["upper"])
    ).astype("int64")
    check(
        train_flagged["is_value_outlier"].equals(expected_train_flag)
        and test_flagged["is_value_outlier"].equals(expected_test_flag),
        "outlier flags use training-derived fences for both sets",
    )

    # 7) Flagged rows retained.
    check(
        len(train_flagged) == len(train)
        and len(test_flagged) == len(test)
        and train_ids | test_ids == set(train_flagged["order_id"]) | set(test_flagged["order_id"]),
        "all flagged rows are retained (no removal or capping)",
    )

    # 8) Imputation values from training data only.
    recomputed_medians, recomputed_mode = compute_imputation_values(train)
    used_columns = ["distance_km", "prep_time_min", "rider_load"]
    check(
        all(abs(medians[c] - recomputed_medians[c]) < 1e-12 for c in used_columns)
        and weather_mode == recomputed_mode,
        "imputation values equal training-only medians/mode",
    )
    for column in used_columns:
        missing_test_rows = test_flagged[column].isna()
        if missing_test_rows.any():
            check(
                bool(
                    (
                        test_imputed.loc[missing_test_rows, column]
                        - recomputed_medians[column]
                    )
                    .abs()
                    .lt(1e-12)
                    .all()
                ),
                f"missing test values in {column} equal the training median",
            )
    missing_test_weather = test_flagged["weather"].isna()
    if missing_test_weather.any():
        check(
            bool((test_imputed.loc[missing_test_weather, "weather"] == weather_mode).all()),
            "missing test weather equals the training mode",
        )

    # 9) Imputed sets have zero missing values.
    check(
        int(train_imputed.isna().sum().sum()) == 0
        and int(test_imputed.isna().sum().sum()) == 0,
        "imputed train and test have zero missing values",
    )

    # 10) Original split frames still hold missing values.
    check(
        missing_before["train"] > 0
        and missing_before["test"] > 0
        and missing_after["train"] == 0
        and missing_after["test"] == 0,
        "train.csv/test.csv keep missing values; imputed files have none",
    )

    # 11) Reproducibility of the split within this process.
    train_again, test_again = train_test_split(
        cleaned,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=cleaned["cancelled"],
    )
    train_again = train_again.sort_values("order_id").reset_index(drop=True)
    test_again = test_again.sort_values("order_id").reset_index(drop=True)
    check(
        train["order_id"].equals(train_again["order_id"])
        and test["order_id"].equals(test_again["order_id"]),
        "random_state=42 reproduces the identical split",
    )

    # --- Report --------------------------------------------------------------
    section = build_report_section(
        train=train,
        test=test,
        fences=fences,
        train_flags=train_flag_count,
        test_flags=test_flag_count,
        medians=medians,
        weather_mode=weather_mode,
        missing_before=missing_before,
        missing_after=missing_after,
        overall_cancel_rate=overall_cancel_rate,
    )
    update_report(section)

    print("\nOutput files:")
    for path in [TRAIN_PATH, TEST_PATH, TRAIN_IMPUTED_PATH, TEST_IMPUTED_PATH]:
        print(f"  {path.relative_to(REPO_ROOT)}  sha256={sha256(path)[:16]}")
    print(f"  {REPORT_PATH.relative_to(REPO_ROOT)} updated")


if __name__ == "__main__":
    main()

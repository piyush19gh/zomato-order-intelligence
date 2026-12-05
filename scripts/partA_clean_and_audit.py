"""Part A cleaning and data-quality audit.

Runs the four assignment cleaning steps on ``data/orders.csv``, verifies the
data-quality invariants, and writes ``reports/partA_data_audit.md``.

Run from the repository root::

    PYTHONPATH=. python scripts/partA_clean_and_audit.py

(or on Windows PowerShell: ``$env:PYTHONPATH="."; python scripts/partA_clean_and_audit.py``)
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

from src.cleaning import (  # noqa: E402  (import after sys.path setup)
    CANONICAL_CITIES,
    clean_orders_with_audit,
)

# No randomness is introduced here; seed defensively for reproducibility.
random.seed(42)
np.random.seed(42)

DATA_PATH = REPO_ROOT / "data" / "orders.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partA_data_audit.md"

# Reference counts from the assignment (rows, missing cells) per stage.
EXPECTED_AUDIT = {
    "Raw": (12_400, 1_245),
    "After step 1": (12_000, 1_200),
    "After step 2": (12_000, 1_440),
    "After step 3": (12_000, 1_440),
    "After step 4": (11_960, 1_437),
}

TIMESTAMP_LOWER = pd.Timestamp("2026-01-01 00:00")
TIMESTAMP_UPPER = pd.Timestamp("2026-04-30 23:59")


def check(condition: bool, message: str) -> None:
    """Fail loudly with a plain assert, then print a PASS line."""
    assert condition, f"FAILED: {message}"
    print(f"PASS - {message}")


def write_audit_report(audit_rows: list[dict[str, object]]) -> None:
    """Write the cleaning-step log as a Markdown table."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Part A Data Audit",
        "",
        "Cleaning applied to `data/orders.csv`, loaded with:",
        "",
        "```python",
        'pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])',
        "```",
        "",
        "Missing cells are counted across `distance_km`, `prep_time_min`,",
        "`rider_load` and `weather`.",
        "",
        "| Stage | Rows | Missing cells |",
        "| --- | ---: | ---: |",
    ]
    for row in audit_rows:
        lines.append(f"| {row['stage']} | {row['rows']:,} | {row['missing_cells']:,} |")

    lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print(f"Repository root: {REPO_ROOT}")
    print(f"Loading: {DATA_PATH.relative_to(REPO_ROOT)}")

    raw = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])
    cleaned, audit_rows = clean_orders_with_audit(raw)

    # --- Cleaning-step audit -------------------------------------------------
    print("\nCleaning-step audit (rows / missing cells):")
    for row in audit_rows:
        expected_rows, expected_missing = EXPECTED_AUDIT[row["stage"]]
        match = (row["rows"] == expected_rows) and (
            row["missing_cells"] == expected_missing
        )
        status = "OK" if match else "MISMATCH"
        print(
            f"  {row['stage']:<14} rows={row['rows']:>6,} "
            f"missing={row['missing_cells']:>5,}  [{status}]"
        )
        assert match, (
            f"{row['stage']} does not match the reference "
            f"(expected {expected_rows:,} rows / {expected_missing:,} missing)"
        )

    # --- Required data-quality assertions -----------------------------------
    print("\nData-quality assertions:")
    check(int(cleaned.duplicated().sum()) == 0, "no duplicate rows remain")

    actual_cities = set(cleaned["city"].unique())
    check(
        actual_cities == set(CANONICAL_CITIES),
        f"exactly the five canonical cities remain: {sorted(actual_cities)}",
    )

    check(bool((cleaned["items"] >= 1).all()), "all items are at least 1")

    distances = cleaned["distance_km"].dropna()
    check(
        bool((distances > 0).all()),
        f"distance_km is positive wherever present (min={distances.min()})",
    )

    check(
        int(cleaned["order_ts"].isna().sum()) == 0,
        "every order_ts parsed successfully",
    )
    check(
        bool(cleaned["order_ts"].between(TIMESTAMP_LOWER, TIMESTAMP_UPPER).all()),
        "every timestamp is within 2026-01-01 00:00 to 2026-04-30 23:59",
    )

    check(
        bool(pd.api.types.is_numeric_dtype(cleaned["order_value_inr"])),
        f"order_value_inr is numeric ({cleaned['order_value_inr'].dtype})",
    )

    # --- Report and final summary -------------------------------------------
    write_audit_report(audit_rows)
    print(f"\nWrote audit report: {REPORT_PATH.relative_to(REPO_ROOT)}")
    print(f"Final cleaned row count: {len(cleaned):,}")


if __name__ == "__main__":
    main()

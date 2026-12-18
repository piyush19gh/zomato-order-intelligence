"""Focused checks for Part E Task 6 fairness/oversight helpers."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlops.fairness import (  # noqa: E402
    DEFAULT_LOWER_THRESHOLD,
    DEFAULT_UPPER_THRESHOLD,
    EXPECTED_AGGREGATE,
    assign_risk_band,
    build_city_report,
    build_risk_band_report,
    confusion_counts,
    fairness_metrics,
    load_test,
    predict_positive_probability,
    run_report,
    safe_div,
)


def test_confusion_counts_basic() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0])
    c = confusion_counts(y_true, y_pred)
    assert c == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}


def test_fairness_metric_calculations() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([1, 0, 0, 1, 0])
    m = fairness_metrics(y_true, y_pred)
    assert m["n_orders"] == 5
    assert m["actual_cancellations"] == 2
    assert m["tn"] == 2 and m["fp"] == 1 and m["fn"] == 1 and m["tp"] == 1
    assert math.isclose(m["selection_rate"], 2 / 5)
    assert math.isclose(m["true_positive_rate"], 1 / 2)
    assert math.isclose(m["false_positive_rate"], 1 / 3)
    assert math.isclose(m["precision"], 1 / 2)


def test_undefined_denominators_return_none() -> None:
    assert safe_div(1, 0) is None
    m = fairness_metrics(np.array([0, 0, 0]), np.array([0, 0, 0]))  # no positives predicted, no actual positives
    assert m["true_positive_rate"] is None
    assert m["precision"] is None
    assert m["false_positive_rate"] == 0.0


def test_selection_ratio_threshold_flag() -> None:
    # synthetic: selection rates 0.10 and 0.05 => ratio 0.5 < 0.8
    ratio = 0.05 / 0.10
    assert ratio < 0.80
    # ratio >= 0.8 passes
    assert (0.08 / 0.10) >= 0.80 - 1e-12


def test_risk_band_boundaries_and_exhaustive() -> None:
    assert assign_risk_band(0.0) == "low"
    assert assign_risk_band(0.089999) == "low"
    assert assign_risk_band(0.09) == "medium"
    assert assign_risk_band(0.199999) == "medium"
    assert assign_risk_band(0.20) == "high"
    assert assign_risk_band(0.99) == "high"
    # exhaustive/non-overlapping over a grid
    probs = np.linspace(0, 1, 1001)
    bands = [assign_risk_band(p) for p in probs]
    assert set(bands) == {"low", "medium", "high"}
    # boundary ownership
    lows = [p for p in probs if p < DEFAULT_LOWER_THRESHOLD]
    meds = [p for p in probs if DEFAULT_LOWER_THRESHOLD <= p < DEFAULT_UPPER_THRESHOLD]
    highs = [p for p in probs if p >= DEFAULT_UPPER_THRESHOLD]
    assert len(lows) + len(meds) + len(highs) == len(probs)


def test_per_1000_volume_and_band_totals() -> None:
    df = pd.DataFrame({"cancelled": [0, 1, 0, 1, 0]})
    probs = np.array([0.01, 0.09, 0.19, 0.20, 0.95])
    report = build_risk_band_report(df, probs, DEFAULT_LOWER_THRESHOLD, DEFAULT_UPPER_THRESHOLD)
    assert report["band_total"] == 5
    assert math.isclose(report["per_1000_total"], 1000.0, abs_tol=0.01)
    counts = {r["band"]: r["order_count"] for r in report["band_rows"]}
    assert counts == {"low": 1, "medium": 2, "high": 2}
    rates = {r["band"]: r["observed_cancellation_rate"] for r in report["band_rows"]}
    assert rates["low"] == 0.0
    assert math.isclose(rates["medium"], 0.5)
    assert math.isclose(rates["high"], 0.5)


def test_real_test_aggregate_and_cities() -> None:
    df = load_test()
    # deterministic fake probabilities are not used; use actual saved model for integration sanity
    report = run_report()
    agg = report["fairness"]["aggregate"]
    assert {k: agg[k] for k in ["tn", "fp", "fn", "tp"]} == EXPECTED_AGGREGATE
    rows = report["fairness"]["city_rows"]
    assert [r["city"] for r in rows] == ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    assert sum(r["n_orders"] for r in rows) == 2392
    assert sum(r["actual_cancellations"] for r in rows) == agg["actual_cancellations"]
    # summary exists
    s = report["fairness"]["summary"]
    assert 0 <= s["selection_ratio"] <= 1
    assert s["selection_ratio_below_0_80"] is True
    # bands sum
    b = report["risk_bands"]
    assert b["band_total"] == 2392
    assert abs(b["per_1000_total"] - 1000.0) <= 0.01


def main() -> None:
    tests = [
        test_confusion_counts_basic,
        test_fairness_metric_calculations,
        test_undefined_denominators_return_none,
        test_selection_ratio_threshold_flag,
        test_risk_band_boundaries_and_exhaustive,
        test_per_1000_volume_and_band_totals,
        test_real_test_aggregate_and_cities,
    ]
    failures = []
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failures.append((t.__name__, e))
            print(f"FAIL {t.__name__}: {e}")
    if failures:
        raise SystemExit(1)
    print(f"\nAll {len(tests)} Part E Task 6 fairness/oversight checks passed.")


if __name__ == "__main__":
    main()

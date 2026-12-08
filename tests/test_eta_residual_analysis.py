"""
Focused checks for Part B Stage 1 task 7 (residual and segment analysis).

Run with:
    .venv\\Scripts\\python.exe tests\\test_eta_residual_analysis.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import partB_eta_residual_analysis as ra  # noqa: E402
from features import DISTANCE_BAND_EDGES, DISTANCE_BAND_LABELS  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
HANDOFF_PATH = REPO_ROOT / "models" / "task6_eta_handoff.joblib"
LOG_PATH = REPO_ROOT / "experiments" / "experiment_log.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_eta_model.md"

TRAIN = pd.read_csv(TRAIN_PATH)
TEST = pd.read_csv(TEST_PATH)
HANDOFF = joblib.load(HANDOFF_PATH)
DF = ra.build_analysis_frame(TEST, HANDOFF)


def test_alignment_and_handoff_identity() -> None:
    assert HANDOFF["selected_model"] == "Lasso"
    assert np.isclose(float(HANDOFF["selected_params"]["alpha"]), 0.002154434690031882)
    assert HANDOFF["data_version"] == "4492ba5574bcfd0f8540cc34d732dcbd7dcfe8293f82bfdc4157df09671a36f7"
    assert len(TEST) == 2392
    actual = np.asarray(HANDOFF["test_actual"], dtype=float)
    pred = np.asarray(HANDOFF["test_predictions"], dtype=float)
    assert len(actual) == len(pred) == len(TEST)
    assert np.array_equal(actual, TEST["delivery_time_min"].to_numpy(dtype=float))
    # alignment by order_id as available in test
    assert TEST["order_id"].nunique() == len(TEST)
    # pipeline prediction order matches saved predictions
    pred2 = np.asarray(HANDOFF["fitted_pipeline_full_train"].predict(TEST), dtype=float)
    assert np.allclose(pred, pred2, rtol=0, atol=1e-9)
    ra.verify_handoff(HANDOFF, TEST, TRAIN)


def test_residual_sign_and_values() -> None:
    expected = DF["actual_delivery_time_min"] - DF["predicted_delivery_time_min"]
    assert np.allclose(DF["residual_min"].to_numpy(), expected.to_numpy())
    # spot check sign: positive residual means actual > predicted (underestimate)
    row = DF.iloc[0]
    assert np.isclose(row["residual_min"], row["actual_delivery_time_min"] - row["predicted_delivery_time_min"])


def test_overall_stats_finite_and_match_final() -> None:
    stats = ra.overall_stats(DF)
    assert stats["n"] == 2392
    for k in ["mean_residual", "std_residual_ddof1", "rmse", "mae"]:
        assert np.isfinite(stats[k])
    # sample std ddof=1
    manual = float(np.std(DF["residual_min"].to_numpy(dtype=float), ddof=1))
    assert np.isclose(stats["std_residual_ddof1"], manual)
    # matches FINAL log / handoff
    log = pd.read_csv(LOG_PATH)
    final = log[log["run_id"] == "FINAL"].iloc[0]
    assert np.isclose(stats["rmse"], float(final["test_rmse"]), atol=1e-6)
    assert np.isclose(stats["mae"], float(final["test_mae"]), atol=1e-6)
    pred = DF["predicted_delivery_time_min"].to_numpy()
    actual = DF["actual_delivery_time_min"].to_numpy()
    assert np.isclose(stats["rmse"], np.sqrt(mean_squared_error(actual, pred)))
    assert np.isclose(stats["mae"], mean_absolute_error(actual, pred))
    assert np.isclose(r2_score(actual, pred), float(final["test_r2"]), atol=1e-6)


def test_city_grouping() -> None:
    cities = ra.city_table(DF)
    assert list(cities["city"]) == ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    assert int(cities["n_orders"].sum()) == 2392
    # counts match actual test
    expected_counts = TEST["city"].value_counts().sort_index()
    for _, r in cities.iterrows():
        assert int(r["n_orders"]) == int(expected_counts[r["city"]])
    assert cities["rmse_min"].between(0, 20).all()
    assert np.isfinite(cities["rmse_min"]).all()


def test_distance_bands_boundaries_and_missing() -> None:
    assert DISTANCE_BAND_EDGES == [-np.inf, 2.0, 5.0, np.inf]
    assert DISTANCE_BAND_LABELS == ["short", "medium", "long"]
    bands = ra.distance_band_table(DF)
    assert bands["distance_band"].tolist() == ["short", "medium", "long", "distance missing"]
    assert int(bands["n_orders"].sum()) == 2392
    # actual counts
    counts = dict(zip(bands["distance_band"], bands["n_orders"]))
    assert counts["short"] == 540
    assert counts["medium"] == 1075
    assert counts["long"] == 686
    assert counts["distance missing"] == 91
    # missing excluded from bands
    missing_mask = TEST["distance_km"].isna()
    assert int(missing_mask.sum()) == 91
    assigned = ra.assign_distance_band(TEST["distance_km"])
    assert (assigned[missing_mask] == "distance missing").all()
    assert (assigned[~missing_mask] != "distance missing").all()
    # boundary semantics
    d = TEST["distance_km"]
    assert (assigned[d <= 2] == "short").all()
    assert (assigned[(d > 2) & (d <= 5)] == "medium").all()
    assert (assigned[d > 5] == "long").all()
    # no overlap / no lost
    assert not assigned.isna().any()
    assert len(assigned) == len(TEST)


def test_reproducible() -> None:
    a = ra.overall_stats(DF)
    b = ra.overall_stats(ra.build_analysis_frame(TEST, HANDOFF))
    assert a == b
    c1 = ra.city_table(DF)
    c2 = ra.city_table(DF)
    pd.testing.assert_frame_equal(c1, c2)
    d1 = ra.distance_band_table(DF)
    d2 = ra.distance_band_table(DF)
    pd.testing.assert_frame_equal(d1, d2)


def test_report_has_required_items() -> None:
    text = REPORT_PATH.read_text(encoding="utf-8")
    required = [
        "## Task 7: residual and segment analysis",
        "residual = actual_delivery_time_min - predicted_delivery_time_min",
        "sample standard deviation (`ddof=1`)",
        "Mean residual (actual - predicted)",
        "City-level RMSE",
        "Distance-band analysis",
        "distance missing",
        "91",
        "3.54",
        "4.91",
        "Model limitations",
    ]
    for item in required:
        assert item in text, item


def test_no_unintended_data_mutation() -> None:
    # key files exist and handoff identity unchanged
    assert TRAIN_PATH.exists() and TEST_PATH.exists() and HANDOFF_PATH.exists() and LOG_PATH.exists()
    h = joblib.load(HANDOFF_PATH)
    assert h["selected_model"] == "Lasso"
    log = pd.read_csv(LOG_PATH)
    assert (log["run_id"] == "FINAL").sum() == 1


def main() -> None:
    tests = [
        test_alignment_and_handoff_identity,
        test_residual_sign_and_values,
        test_overall_stats_finite_and_match_final,
        test_city_grouping,
        test_distance_bands_boundaries_and_missing,
        test_reproducible,
        test_report_has_required_items,
        test_no_unintended_data_mutation,
    ]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} Stage 1 task 7 residual checks passed.")


if __name__ == "__main__":
    main()

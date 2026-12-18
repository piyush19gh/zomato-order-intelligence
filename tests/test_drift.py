"""Focused checks for Part E Task 5 drift detection."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlops.drift import (  # noqa: E402
    EXPECTED_TEST_HEAVY_RAIN,
    EXPECTED_TEST_WEATHER_MISSING,
    EXPECTED_TRAIN_WEATHER_MISSING,
    PSI_EPSILON,
    PSI_QUANTILE_BINS,
    TARGET_TEST_HEAVY_RAIN_COUNT,
    analyze_numeric_feature,
    analyze_weather,
    build_drift_table,
    classify_psi,
    load_csv,
    make_shifted_test_copy,
    numeric_psi,
    numeric_quantile_bins,
    psi_from_shares,
    smooth_shares,
    weather_category_counts,
)


def test_identical_numeric_distribution_zero_psi() -> None:
    ref = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    cur = ref.copy()
    out = numeric_psi(ref, cur, quantile_bins=10)
    assert out["bin_count"] == 10
    assert abs(out["psi"]) < 1e-12


def test_known_numeric_shift_has_positive_psi_and_ks() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 2000)
    cur = rng.normal(1.0, 1, 2000)
    out = numeric_psi(ref, cur, quantile_bins=10)
    assert out["psi"] > 0.1
    from scipy.stats import ks_2samp

    ks = ks_2samp(ref, cur)
    assert ks.statistic > 0.2


def test_duplicate_quantile_edges_collapse() -> None:
    ref = np.array([1, 1, 1, 1, 2, 2, 2, 2, 3, 3], dtype=float)
    bins = numeric_quantile_bins(ref, quantile_bins=10)
    assert bins["bin_count"] < 10
    assert len(bins["edges"]) == bins["bin_count"] + 1 or bins["single_bin"] is False
    out = numeric_psi(ref, np.array([1, 2, 3, 3, 3], dtype=float), quantile_bins=10)
    assert out["bin_count"] == bins["bin_count"]
    assert math.isfinite(out["psi"])


def test_promo_used_single_bin_zero_by_definition() -> None:
    # Mirrors real promo_used: reference quantiles collapse to unique edges [0,1]
    # (no interior edges), so the feature collapses to one bin and PSI is 0.
    ref = np.repeat([0.0, 1.0], [72, 28])
    cur = np.repeat([0.0, 1.0], [60, 40])
    out = numeric_psi(ref, cur, quantile_bins=10)
    assert out["bin_count"] == 1
    assert out["psi"] == 0.0


def test_no_empty_bins_not_altered_by_smoothing() -> None:
    expected = np.array([0.2, 0.3, 0.5])
    actual = np.array([0.25, 0.25, 0.5])
    smoothed_expected = smooth_shares(expected, epsilon=PSI_EPSILON)
    smoothed_actual = smooth_shares(actual, epsilon=PSI_EPSILON)
    assert np.allclose(smoothed_expected, expected)
    assert np.allclose(smoothed_actual, actual)
    # PSI matches unsmoothed calculation when there are no empty bins.
    manual = float(np.sum((actual - expected) * np.log(actual / expected)))
    assert math.isclose(psi_from_shares(expected, actual, epsilon=PSI_EPSILON), manual, rel_tol=0, abs_tol=1e-15)


def test_empty_bin_smoothing_is_finite() -> None:
    expected = np.array([0.5, 0.5, 0.0])
    actual = np.array([0.5, 0.5, 0.0])
    psi = psi_from_shares(expected, actual, epsilon=PSI_EPSILON)
    assert abs(psi) < 1e-12
    # one empty bin in actual only: only the zero bin gets epsilon
    psi2 = psi_from_shares(np.array([0.5, 0.5]), np.array([1.0, 0.0]), epsilon=PSI_EPSILON)
    assert math.isfinite(psi2)
    assert psi2 > 0


def test_out_of_reference_range_values_counted() -> None:
    ref = np.arange(0, 100, dtype=float)
    cur = np.array([-100, 0, 50, 99, 1000], dtype=float)
    out = numeric_psi(ref, cur, quantile_bins=10)
    assert out["bin_count"] == 10
    assert sum(out["current_counts"]) == 5
    assert out["psi"] > 0


def test_missing_numeric_values_ignored_independently() -> None:
    ref_df = pd.DataFrame({"distance_km": [1.0, 2.0, np.nan, 3.0, 4.0]})
    cur_df = pd.DataFrame({"distance_km": [1.0, np.nan, np.nan, 4.0]})
    result = analyze_numeric_feature(ref_df, cur_df, "distance_km")
    assert result.reference_count == 4
    assert result.current_count == 2
    assert result.details["reference_missing"] == 1
    assert result.details["current_missing"] == 2
    assert math.isfinite(result.psi)


def test_weather_psi_four_categories_including_missing() -> None:
    ref = pd.DataFrame({"weather": ["clear", "rain", "heavy_rain", np.nan, "clear"]})
    cur = pd.DataFrame({"weather": ["clear", "clear", "heavy_rain", np.nan, np.nan]})
    result = analyze_weather(ref, cur)
    assert result.bin_or_category_count == 4
    assert result.ks_statistic is None
    assert result.ks_pvalue is None
    assert result.details["reference_counts"]["missing"] == 1
    assert result.details["current_counts"]["missing"] == 2
    assert set(result.details["categories"]) == {"clear", "rain", "heavy_rain", "missing"}


def test_drift_classification_boundaries() -> None:
    assert classify_psi(0.0) == "no_drift"
    assert classify_psi(0.099999) == "no_drift"
    assert classify_psi(0.10) == "monitor"
    assert classify_psi(0.2) == "monitor"
    assert classify_psi(0.2000001) == "significant_drift"


def test_shifted_copy_exact_distance_and_weather_rules() -> None:
    test_df = load_csv(REPO_ROOT / "data" / "test.csv")
    original = test_df.copy(deep=True)
    shifted, meta = make_shifted_test_copy(test_df, seed=42)

    # original unchanged
    pd.testing.assert_frame_equal(test_df, original)

    # exact distance shift
    orig_dist = pd.to_numeric(original["distance_km"], errors="coerce")
    shifted_dist = pd.to_numeric(shifted["distance_km"], errors="coerce")
    mask = orig_dist.notna()
    assert np.allclose(shifted_dist[mask], orig_dist[mask] + 4.0)
    assert int((orig_dist.isna() & shifted_dist.isna()).sum()) == int(orig_dist.isna().sum())

    # exact heavy rain count
    assert int((original["weather"] == "heavy_rain").sum()) == EXPECTED_TEST_HEAVY_RAIN
    assert int((shifted["weather"] == "heavy_rain").sum()) == TARGET_TEST_HEAVY_RAIN_COUNT
    assert meta["rows_relabelled_to_heavy_rain"] == 414
    assert meta["selected_unique_indices_count"] == 414

    # selected rows came from non-heavy-rain including missing
    changed = shifted.index[~(original["weather"].eq(shifted["weather"]) | (original["weather"].isna() & shifted["weather"].isna()))]
    assert len(changed) == 414
    assert all(original.loc[i, "weather"] != "heavy_rain" for i in changed)
    # ensure at least one missing-weather row was eligible in dataset and can be selected by rule; not asserting selected contains one unless deterministic result does
    assert int(original["weather"].isna().sum()) == EXPECTED_TEST_WEATHER_MISSING


def test_shifted_copy_deterministic_and_only_target_columns_change() -> None:
    test_df = load_csv(REPO_ROOT / "data" / "test.csv")
    shifted1, meta1 = make_shifted_test_copy(test_df, seed=42)
    shifted2, meta2 = make_shifted_test_copy(test_df, seed=42)
    pd.testing.assert_frame_equal(shifted1, shifted2)
    assert meta1["selected_indices_preview"] == meta2["selected_indices_preview"]

    other_cols = [c for c in test_df.columns if c not in {"distance_km", "weather"}]
    pd.testing.assert_frame_equal(test_df[other_cols], shifted1[other_cols])


def test_real_dataset_reference_counts_and_original_acceptance() -> None:
    train = load_csv(REPO_ROOT / "data" / "train.csv")
    test = load_csv(REPO_ROOT / "data" / "test.csv")
    assert len(train) == 9568
    assert len(test) == 2392
    assert int(train["weather"].isna().sum()) == EXPECTED_TRAIN_WEATHER_MISSING
    assert int(test["weather"].isna().sum()) == EXPECTED_TEST_WEATHER_MISSING
    assert int((test["weather"] == "heavy_rain").sum()) == EXPECTED_TEST_HEAVY_RAIN

    results = build_drift_table(train, test)
    by_feature = {r.feature: r for r in results}
    assert by_feature["promo_used"].bin_or_category_count == 1
    assert by_feature["promo_used"].psi == 0.0
    assert by_feature["weather"].bin_or_category_count == 4
    assert max(r.psi for r in results) <= 0.20

    shifted, _ = make_shifted_test_copy(test, seed=42)
    shifted_results = build_drift_table(train, shifted)
    shifted_by = {r.feature: r for r in shifted_results}
    assert shifted_by["distance_km"].psi > 0.20


def main() -> None:
    tests = [
        test_identical_numeric_distribution_zero_psi,
        test_known_numeric_shift_has_positive_psi_and_ks,
        test_duplicate_quantile_edges_collapse,
        test_promo_used_single_bin_zero_by_definition,
        test_no_empty_bins_not_altered_by_smoothing,
        test_empty_bin_smoothing_is_finite,
        test_out_of_reference_range_values_counted,
        test_missing_numeric_values_ignored_independently,
        test_weather_psi_four_categories_including_missing,
        test_drift_classification_boundaries,
        test_shifted_copy_exact_distance_and_weather_rules,
        test_shifted_copy_deterministic_and_only_target_columns_change,
        test_real_dataset_reference_counts_and_original_acceptance,
    ]
    failures = []
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:
            failures.append((test.__name__, exc))
            print(f"FAIL {test.__name__}: {exc}")
    if failures:
        raise SystemExit(1)
    print(f"\nAll {len(tests)} Part E Task 5 drift checks passed.")


if __name__ == "__main__":
    main()

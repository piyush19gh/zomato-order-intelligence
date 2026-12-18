"""Part E Task 5 drift detection for frozen Zomato datasets.

Compares data/train.csv (reference) against data/test.csv (current) and a
deterministically shifted test copy. No model loading, retraining, or dataset
mutation is performed.

PSI smoothing convention (documented): raw bin/category shares are computed as
count / total_non_missing (or total_rows for weather categories). Epsilon
(1e-4, per assignment) is added only to zero-proportion bins/categories; nonzero
bins/categories are left unchanged. The resulting vector is then renormalized to
sum to 1 so PSI uses a valid probability distribution for the natural-log ratio.
This makes empty bins finite without perturbing distributions that have no empty
bins. PSI = sum((actual - expected) * ln(actual / expected)).

Numeric binning convention: reference quantile edges are computed with
numpy.quantile at 10 equal intervals (11 quantile points). Duplicate edges are
dropped. If one unique edge remains (constant/discrete-collapsed feature), a
single bin is used and PSI is 0 by definition. Otherwise interior edges are used
and outer bins are extended to +/- infinity so current values outside the
reference range are counted.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

# Approved Part B feature contract status (all six monitored inputs are model
# features in the frozen pipelines; prep_time_min/rider_load are monitored with
# explicit availability assumptions documented in Part B).
MODEL_FEATURE_STATUS = {
    "items": "model_feature",
    "order_value_inr": "model_feature",
    "distance_km": "model_feature",
    "prep_time_min": "model_feature_with_assumption",
    "rider_load": "model_feature_with_assumption",
    "promo_used": "model_feature",
    "weather": "model_feature_categorical",
}

WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
PSI_EPSILON = 1e-4
PSI_QUANTILE_BINS = 10

EXPECTED_TRAIN_ROWS = 9568
EXPECTED_TEST_ROWS = 2392
EXPECTED_TRAIN_WEATHER_MISSING = 193
EXPECTED_TEST_WEATHER_MISSING = 46
EXPECTED_TEST_HEAVY_RAIN = 184
TARGET_TEST_HEAVY_RAIN_COUNT = 598
TARGET_TEST_HEAVY_RAIN_SHARE = 0.25
SHIFT_DISTANCE_KM_DELTA = 4.0
SHIFT_RANDOM_SEED = 42


@dataclass(frozen=True)
class DriftResult:
    feature: str
    feature_type: str
    reference_count: int
    current_count: int
    bin_or_category_count: int
    ks_statistic: float | None
    ks_pvalue: float | None
    psi: float
    status: str
    model_feature_status: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "feature_type": self.feature_type,
            "reference_count": self.reference_count,
            "current_count": self.current_count,
            "bin_or_category_count": self.bin_or_category_count,
            "ks_statistic": self.ks_statistic,
            "ks_pvalue": self.ks_pvalue,
            "psi": self.psi,
            "status": self.status,
            "model_feature_status": self.model_feature_status,
            "details": self.details,
        }


def load_csv(path: Path | str = TRAIN_PATH) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _is_missing(value: Any) -> bool:
    return pd.isna(value)


def non_missing_numeric(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce")
    arr = values.to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def classify_psi(psi: float) -> str:
    if psi < 0.10:
        return "no_drift"
    if psi <= 0.20:
        return "monitor"
    return "significant_drift"


def smooth_shares(shares: np.ndarray, epsilon: float = PSI_EPSILON) -> np.ndarray:
    raw = np.asarray(shares, dtype=float)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("shares must be a non-empty 1D array")
    if np.any(raw < 0) or not np.isfinite(raw).all():
        raise ValueError("shares must be finite and nonnegative")
    smoothed = raw.copy()
    zero_mask = smoothed == 0.0
    if np.any(zero_mask):
        smoothed[zero_mask] = float(epsilon)
    total = float(smoothed.sum())
    if total <= 0:
        raise ValueError("smoothed share total must be positive")
    return smoothed / total


def psi_from_shares(expected: np.ndarray, actual: np.ndarray, epsilon: float = PSI_EPSILON) -> float:
    expected_s = smooth_shares(np.asarray(expected, dtype=float), epsilon=epsilon)
    actual_s = smooth_shares(np.asarray(actual, dtype=float), epsilon=epsilon)
    if expected_s.shape != actual_s.shape:
        raise ValueError("expected and actual share shapes must match")
    value = float(np.sum((actual_s - expected_s) * np.log(actual_s / expected_s)))
    # numerical noise can produce tiny negative values like -1e-16
    if abs(value) < 1e-15:
        value = 0.0
    return value


def numeric_quantile_bins(reference: np.ndarray, quantile_bins: int = PSI_QUANTILE_BINS) -> dict[str, Any]:
    ref = np.asarray(reference, dtype=float)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        raise ValueError("reference numeric distribution is empty")
    quantiles = np.linspace(0.0, 1.0, quantile_bins + 1)
    raw_edges = np.quantile(ref, quantiles)
    unique_edges = np.unique(raw_edges.astype(float))
    if unique_edges.size <= 1:
        return {
            "bin_count": 1,
            "edges": unique_edges.tolist(),
            "bin_edges": [-math.inf, math.inf],
            "single_bin": True,
        }
    interior = unique_edges[1:-1]
    bin_edges = np.concatenate(([-math.inf], interior, [math.inf]))
    # Guard against duplicate interior edges after inf extension (should not happen).
    if np.any(np.diff(bin_edges) <= 0):
        # Fall back to strict unique sequence while preserving outer infinities.
        cleaned = [-math.inf]
        for edge in interior.tolist():
            if edge > cleaned[-1]:
                cleaned.append(float(edge))
        cleaned.append(math.inf)
        bin_edges = np.asarray(cleaned, dtype=float)
    return {
        "bin_count": int(len(bin_edges) - 1),
        "edges": unique_edges.tolist(),
        "bin_edges": bin_edges.tolist(),
        "single_bin": False,
    }


def numeric_psi(reference: np.ndarray, current: np.ndarray, quantile_bins: int = PSI_QUANTILE_BINS) -> dict[str, Any]:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    bin_info = numeric_quantile_bins(ref, quantile_bins=quantile_bins)
    if bin_info["single_bin"]:
        return {
            "psi": 0.0,
            "bin_count": 1,
            "reference_counts": [int(ref.size)],
            "current_counts": [int(cur.size)],
            "reference_shares": [1.0] if ref.size else [0.0],
            "current_shares": [1.0] if cur.size else [0.0],
            "bin_edges": bin_info["bin_edges"],
            "unique_reference_quantile_edges": bin_info["edges"],
        }

    edges = np.asarray(bin_info["bin_edges"], dtype=float)
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_total = int(ref_counts.sum())
    cur_total = int(cur_counts.sum())
    ref_shares = ref_counts / ref_total if ref_total else np.zeros_like(ref_counts, dtype=float)
    cur_shares = cur_counts / cur_total if cur_total else np.zeros_like(cur_counts, dtype=float)
    psi = psi_from_shares(ref_shares, cur_shares, epsilon=PSI_EPSILON)
    return {
        "psi": psi,
        "bin_count": int(len(edges) - 1),
        "reference_counts": [int(x) for x in ref_counts.tolist()],
        "current_counts": [int(x) for x in cur_counts.tolist()],
        "reference_shares": [float(x) for x in ref_shares.tolist()],
        "current_shares": [float(x) for x in cur_shares.tolist()],
        "bin_edges": [float(x) for x in edges.tolist()],
        "unique_reference_quantile_edges": bin_info["edges"],
        "smoothing": "epsilon_1e-4_applied_only_to_zero_bins_then_renormalized",
    }


def numeric_ks(reference: np.ndarray, current: np.ndarray) -> dict[str, float | None]:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        return {"ks_statistic": None, "ks_pvalue": None}
    result = ks_2samp(ref, cur, method="auto")
    return {"ks_statistic": float(result.statistic), "ks_pvalue": float(result.pvalue)}


def analyze_numeric_feature(reference_df: pd.DataFrame, current_df: pd.DataFrame, feature: str) -> DriftResult:
    ref = non_missing_numeric(reference_df[feature])
    cur = non_missing_numeric(current_df[feature])
    psi_details = numeric_psi(ref, cur, quantile_bins=PSI_QUANTILE_BINS)
    ks = numeric_ks(ref, cur)
    psi = float(psi_details["psi"])
    return DriftResult(
        feature=feature,
        feature_type="numeric",
        reference_count=int(ref.size),
        current_count=int(cur.size),
        bin_or_category_count=int(psi_details["bin_count"]),
        ks_statistic=ks["ks_statistic"],
        ks_pvalue=ks["ks_pvalue"],
        psi=psi,
        status=classify_psi(psi),
        model_feature_status=MODEL_FEATURE_STATUS.get(feature, "unknown"),
        details={
            "reference_missing": int(reference_df[feature].isna().sum()),
            "current_missing": int(current_df[feature].isna().sum()),
            "psi_epsilon": PSI_EPSILON,
            "psi_binning": "reference_quantiles_10_bins_drop_duplicate_edges_outer_bins_infinite",
            "psi_smoothing": "epsilon_applied_only_to_zero_proportion_bins_then_renormalized",
            **psi_details,
        },
    )


def weather_category_counts(df: pd.DataFrame, column: str = "weather") -> dict[str, int]:
    counts: dict[str, int] = {}
    series = df[column]
    for category in WEATHER_CATEGORIES:
        if category == "missing":
            counts[category] = int(series.isna().sum())
        else:
            counts[category] = int((series == category).sum())
    return counts


def analyze_weather(reference_df: pd.DataFrame, current_df: pd.DataFrame, column: str = "weather") -> DriftResult:
    ref_counts = weather_category_counts(reference_df, column=column)
    cur_counts = weather_category_counts(current_df, column=column)
    ref_total = int(sum(ref_counts.values()))
    cur_total = int(sum(cur_counts.values()))
    ref_shares = np.array([ref_counts[c] / ref_total for c in WEATHER_CATEGORIES], dtype=float)
    cur_shares = np.array([cur_counts[c] / cur_total for c in WEATHER_CATEGORIES], dtype=float)
    psi = psi_from_shares(ref_shares, cur_shares, epsilon=PSI_EPSILON)
    return DriftResult(
        feature=column,
        feature_type="categorical",
        reference_count=ref_total,
        current_count=cur_total,
        bin_or_category_count=len(WEATHER_CATEGORIES),
        ks_statistic=None,
        ks_pvalue=None,
        psi=float(psi),
        status=classify_psi(float(psi)),
        model_feature_status=MODEL_FEATURE_STATUS.get(column, "unknown"),
        details={
            "categories": WEATHER_CATEGORIES,
            "reference_counts": ref_counts,
            "current_counts": cur_counts,
            "reference_shares": {c: float(ref_counts[c] / ref_total) for c in WEATHER_CATEGORIES},
            "current_shares": {c: float(cur_counts[c] / cur_total) for c in WEATHER_CATEGORIES},
            "psi_epsilon": PSI_EPSILON,
            "psi_smoothing": "epsilon_applied_only_to_zero_proportion_categories_then_renormalized",
            "missing_treated_as_category": True,
        },
    )


def make_shifted_test_copy(test_df: pd.DataFrame, *, seed: int = SHIFT_RANDOM_SEED) -> tuple[pd.DataFrame, dict[str, Any]]:
    shifted = test_df.copy(deep=True)
    original = test_df.copy(deep=True)

    # A) Add +4 km to every non-missing distance_km.
    distance = pd.to_numeric(shifted["distance_km"], errors="coerce")
    non_missing_mask = distance.notna()
    shifted.loc[non_missing_mask, "distance_km"] = distance.loc[non_missing_mask] + SHIFT_DISTANCE_KM_DELTA

    # B) Relabel rows until heavy_rain is exactly 25% of rows.
    total_rows = len(shifted)
    target_heavy = int(round(total_rows * TARGET_TEST_HEAVY_RAIN_SHARE))
    if target_heavy != TARGET_TEST_HEAVY_RAIN_COUNT:
        raise AssertionError(
            f"target heavy_rain count mismatch: got {target_heavy}, expected {TARGET_TEST_HEAVY_RAIN_COUNT}"
        )
    current_heavy_mask = shifted["weather"] == "heavy_rain"
    current_heavy = int(current_heavy_mask.sum())
    needed = target_heavy - current_heavy
    if needed != (TARGET_TEST_HEAVY_RAIN_COUNT - EXPECTED_TEST_HEAVY_RAIN):
        raise AssertionError("unexpected heavy_rain delta")
    eligible_indices = shifted.index[~current_heavy_mask].tolist()
    if len(eligible_indices) < needed:
        raise AssertionError("not enough eligible rows to relabel")
    rng = np.random.default_rng(seed)
    selected = rng.choice(np.asarray(eligible_indices), size=needed, replace=False)
    selected = [int(x) for x in selected.tolist()]
    if len(selected) != needed:
        raise AssertionError("selected row count mismatch")
    if len(set(selected)) != len(selected):
        raise AssertionError("selected indices are not unique")
    if any(bool(current_heavy_mask.loc[i]) for i in selected):
        raise AssertionError("selected rows include existing heavy_rain rows")
    shifted.loc[selected, "weather"] = "heavy_rain"

    # Assertions / audit.
    final_heavy = int((shifted["weather"] == "heavy_rain").sum())
    if final_heavy != target_heavy:
        raise AssertionError(f"final heavy_rain count {final_heavy} != target {target_heavy}")
    selected_set = set(selected)
    changed_weather_rows = int((original["weather"].astype("object").where(~original["weather"].isna(), None) != shifted["weather"].astype("object").where(~shifted["weather"].isna(), None)).sum())
    # The comparison above treats NaN as equal in this form only when both NaN; easier use explicit mask.
    changed_weather_mask = ~(original["weather"].eq(shifted["weather"]) | (original["weather"].isna() & shifted["weather"].isna()))
    changed_weather_rows = int(changed_weather_mask.sum())
    if changed_weather_rows != needed:
        raise AssertionError("weather changed row count mismatch")
    if set(shifted.index[changed_weather_mask].tolist()) != selected_set:
        raise AssertionError("changed weather rows do not match selected indices")

    # Distance checks.
    orig_dist = pd.to_numeric(original["distance_km"], errors="coerce")
    shifted_dist = pd.to_numeric(shifted["distance_km"], errors="coerce")
    missing_preserved = int((orig_dist.isna() & shifted_dist.isna()).sum()) == int(orig_dist.isna().sum())
    non_missing_delta_ok = bool(np.allclose(shifted_dist[non_missing_mask].to_numpy(dtype=float), orig_dist[non_missing_mask].to_numpy(dtype=float) + SHIFT_DISTANCE_KM_DELTA, rtol=0, atol=1e-9))
    if not missing_preserved or not non_missing_delta_ok:
        raise AssertionError("distance shift rule violated")

    # All other columns unchanged.
    other_columns = [c for c in original.columns if c not in {"distance_km", "weather"}]
    others_unchanged = bool(original[other_columns].equals(shifted[other_columns]))
    if not others_unchanged:
        # allow NaN-safe equality check before failing
        eq = original[other_columns].compare(shifted[other_columns])
        if not eq.empty:
            raise AssertionError(f"unexpected column changes outside distance_km/weather: {eq.columns.get_level_values(0).unique().tolist()}")

    metadata = {
        "seed": seed,
        "total_rows": total_rows,
        "original_heavy_rain_count": current_heavy,
        "target_heavy_rain_count": target_heavy,
        "rows_relabelled_to_heavy_rain": needed,
        "selected_unique_indices_count": len(selected_set),
        "selected_indices_preview": sorted(selected)[:10],
        "distance_km_non_missing_shifted": int(non_missing_mask.sum()),
        "distance_km_missing_preserved": int(orig_dist.isna().sum()),
        "other_columns_unchanged": others_unchanged,
        "changed_weather_rows": changed_weather_rows,
    }
    return shifted, metadata


def build_drift_table(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> list[DriftResult]:
    results = [analyze_numeric_feature(reference_df, current_df, feature) for feature in NUMERIC_FEATURES]
    results.append(analyze_weather(reference_df, current_df, column="weather"))
    return results


def result_to_row(result: DriftResult) -> dict[str, Any]:
    return {
        "feature": result.feature,
        "type": result.feature_type,
        "model_feature_status": result.model_feature_status,
        "reference_count": result.reference_count,
        "current_count": result.current_count,
        "bin_or_category_count": result.bin_or_category_count,
        "ks_statistic": None if result.ks_statistic is None else round(result.ks_statistic, 6),
        "ks_pvalue": None if result.ks_pvalue is None else round(result.ks_pvalue, 6),
        "psi": round(result.psi, 6),
        "status": result.status,
    }


def assert_reference_expectations(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    if len(train_df) != EXPECTED_TRAIN_ROWS or len(test_df) != EXPECTED_TEST_ROWS:
        raise AssertionError("unexpected train/test row counts")
    train_missing = int(train_df["weather"].isna().sum())
    test_missing = int(test_df["weather"].isna().sum())
    if train_missing != EXPECTED_TRAIN_WEATHER_MISSING or test_missing != EXPECTED_TEST_WEATHER_MISSING:
        raise AssertionError(
            f"unexpected weather missing counts: train={train_missing}, test={test_missing}"
        )
    test_heavy = int((test_df["weather"] == "heavy_rain").sum())
    if test_heavy != EXPECTED_TEST_HEAVY_RAIN:
        raise AssertionError(f"unexpected test heavy_rain count: {test_heavy}")


def render_table(title: str, results: list[DriftResult]) -> str:
    rows = [result_to_row(r) for r in results]
    df = pd.DataFrame(rows)
    return f"## {title}\n{df.to_markdown(index=False)}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Part E Task 5 drift detection")
    parser.add_argument("--train", default=str(TRAIN_PATH))
    parser.add_argument("--test", default=str(TEST_PATH))
    parser.add_argument("--json", action="store_true", help="Emit JSON summary after tables")
    args = parser.parse_args()

    train_df = load_csv(args.train)
    test_df = load_csv(args.test)
    assert_reference_expectations(train_df, test_df)

    original_results = build_drift_table(train_df, test_df)
    shifted_df, shift_meta = make_shifted_test_copy(test_df, seed=SHIFT_RANDOM_SEED)
    shifted_results = build_drift_table(train_df, shifted_df)

    # acceptance checks
    original_bad = [r.feature for r in original_results if r.psi > 0.20]
    shifted_distance = next(r for r in shifted_results if r.feature == "distance_km")
    shifted_distance_ok = shifted_distance.psi > 0.20

    print(render_table("Drift table A: train vs original test", original_results))
    print()
    print(render_table("Drift table B: train vs shifted test", shifted_results))
    print()
    print("## Shift metadata")
    print(json.dumps(shift_meta, indent=2, sort_keys=True))
    print()
    print("## Weather counts")
    print(json.dumps({
        "train_reference": weather_category_counts(train_df),
        "test_original": weather_category_counts(test_df),
        "test_shifted": weather_category_counts(shifted_df),
    }, indent=2, sort_keys=True))
    print()
    print("## Acceptance checks")
    print(json.dumps({
        "original_all_psi_le_0_20": len(original_bad) == 0,
        "original_features_over_0_20": original_bad,
        "shifted_distance_km_psi_gt_0_20": shifted_distance_ok,
        "shifted_distance_km_psi": shifted_distance.psi,
    }, indent=2, sort_keys=True))

    if args.json:
        print()
        print("## JSON summary")
        print(json.dumps({
            "original": [r.to_dict() for r in original_results],
            "shifted": [r.to_dict() for r in shifted_results],
            "shift_metadata": shift_meta,
        }, indent=2, sort_keys=True))

    return 0 if (len(original_bad) == 0 and shifted_distance_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

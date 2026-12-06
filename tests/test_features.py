"""
Focused checks for Part B Stage 1 task 1-2 feature engineering.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe tests\\test_features.py

The functions are named ``test_*`` so pytest can also collect them later, but the
file has no third-party test dependency: ``main`` runs the assertions directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
    make_preprocessor,
)

RESTAURANTS_PATH = REPO_ROOT / "data" / "restaurants.csv"


def _order(**overrides: object) -> dict[str, object]:
    """One raw order row with every column build_features may read."""
    row: dict[str, object] = {
        "order_id": 1,
        "customer_id": 1,
        "restaurant_id": 1,
        "order_ts": "2026-01-01 12:00:00",
        "city": "Pune",
        "items": 2,
        "order_value_inr": 500.0,
        "distance_km": 3.0,
        "prep_time_min": 20.0,
        "rider_load": 1.0,
        "weather": "clear",
        "payment_mode": "upi",
        "promo_used": 0,
        "delivery_time_min": 50.0,
        "cancelled": 0,
        "refund_issued": 0,
        "is_value_outlier": 0,
    }
    row.update(overrides)
    return row


def _frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_feature_generation() -> None:
    source = _frame([_order(restaurant_id=1)])
    result = build_features(source, {1: 5})

    assert len(result) == len(source), "left join must not drop orders"
    for column in FEATURE_COLUMNS:
        assert column in result.columns, f"missing engineered feature: {column}"

    assert set(NUMERIC_FEATURES).isdisjoint(CATEGORICAL_FEATURES)
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS))


def test_restaurant_join() -> None:
    restaurants = pd.read_csv(RESTAURANTS_PATH)
    chosen = restaurants.iloc[0]
    restaurant_id = int(chosen["restaurant_id"])

    result = build_features(_frame([_order(restaurant_id=restaurant_id)]), {})
    row = result.iloc[0]

    assert row["cuisine"] == chosen["cuisine"]
    assert np.isclose(row["rating"], chosen["rating"])
    assert np.isclose(row["avg_prep_min"], chosen["avg_prep_min"])
    assert int(row["price_tier"]) == int(chosen["price_tier"])


def test_frequency_encoding_uses_supplied_dictionary() -> None:
    source = _frame(
        [
            _order(order_id=1, restaurant_id=1),
            _order(order_id=2, restaurant_id=2),
            _order(order_id=3, restaurant_id=2),
        ]
    )

    # The dictionary is deliberately different from the value counts inside the
    # frame: build_features must look ids up, never recompute counts.
    freq_counts = {1: 10, 2: 3}
    result = build_features(source, freq_counts)

    assert result.loc[result["order_id"] == 1, "restaurant_freq"].iloc[0] == 10.0
    assert (result.loc[result["order_id"] != 1, "restaurant_freq"] == 3.0).all()

    recomputed = build_features(source, {2: 999})
    assert (recomputed.loc[recomputed["restaurant_id"] == 2, "restaurant_freq"] == 999.0).all()


def test_missing_and_unseen_restaurant_ids_get_zero() -> None:
    freq_counts = {1: 7}
    source = _frame(
        [
            _order(order_id=1, restaurant_id=1),
            _order(order_id=2, restaurant_id=999999),
        ]
    )
    result = build_features(source, freq_counts).set_index("order_id")

    assert result.loc[1, "restaurant_freq"] == 7.0
    assert result.loc[2, "restaurant_freq"] == 0.0


def test_cyclical_hour_features() -> None:
    rows = [_order(order_id=h, order_ts=f"2026-01-01 {h:02d}:00:00") for h in (0, 6, 12, 18)]
    result = build_features(_frame(rows), {})

    expected_sin = np.sin(2.0 * np.pi * np.array([0, 6, 12, 18], dtype=float) / 24.0)
    expected_cos = np.cos(2.0 * np.pi * np.array([0, 6, 12, 18], dtype=float) / 24.0)

    np.testing.assert_allclose(result["hour"].to_numpy(), [0, 6, 12, 18], atol=1e-12)
    np.testing.assert_allclose(result["hour_sin"].to_numpy(), expected_sin, atol=1e-12)
    np.testing.assert_allclose(result["hour_cos"].to_numpy(), expected_cos, atol=1e-12)


def test_peak_hour_flag() -> None:
    hours = [18, 19, 20, 21, 22]
    rows = [_order(order_id=h, order_ts=f"2026-01-01 {h:02d}:00:00") for h in hours]
    result = build_features(_frame(rows), {})

    np.testing.assert_array_equal(result["is_peak_hour"].to_numpy(), [0, 1, 1, 1, 0])


def test_interaction_and_binned_features() -> None:
    rows = [
        _order(order_id=1, weather="clear", distance_km=1.0),
        _order(order_id=2, weather="rain", distance_km=3.0),
        _order(order_id=3, weather="heavy_rain", distance_km=6.0),
        _order(order_id=4, weather="clear", distance_km=np.nan),
    ]
    result = build_features(_frame(rows), {}).set_index("order_id")

    # Interaction: distance multiplied by a rain/heavy_rain indicator.
    assert result.loc[1, "distance_x_rain"] == 0.0
    assert result.loc[2, "distance_x_rain"] == 3.0
    assert result.loc[3, "distance_x_rain"] == 6.0
    assert np.isnan(result.loc[4, "distance_x_rain"])

    # Binned feature: fixed edges at 2 km and 5 km, missing gets its own bucket.
    assert result.loc[1, "distance_band"] == "short"
    assert result.loc[2, "distance_band"] == "medium"
    assert result.loc[3, "distance_band"] == "long"
    assert result.loc[4, "distance_band"] == "missing"


def test_no_target_leakage() -> None:
    leaky_columns = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier",
    }
    assert set(FEATURE_COLUMNS).isdisjoint(leaky_columns)

    base = _order()
    changed_target = dict(base, delivery_time_min=999.0)
    changed_outcome = dict(base, cancelled=1, refund_issued=1)

    base_row = build_features(_frame([base]), {1: 1}).iloc[0]
    target_row = build_features(_frame([changed_target]), {1: 1}).iloc[0]
    outcome_row = build_features(_frame([changed_outcome]), {1: 1}).iloc[0]

    for column in FEATURE_COLUMNS:
        pd.testing.assert_series_equal(
            pd.Series([base_row[column]]),
            pd.Series([target_row[column]]),
            check_names=False,
        )
        pd.testing.assert_series_equal(
            pd.Series([base_row[column]]),
            pd.Series([outcome_row[column]]),
            check_names=False,
        )


def test_preprocessing_is_finite_and_keeps_rows() -> None:
    rows = [
        _order(order_id=1, distance_km=1.0, weather="clear"),
        _order(order_id=2, distance_km=3.0, weather="rain"),
        _order(order_id=3, distance_km=6.0, weather="heavy_rain"),
        _order(order_id=4, distance_km=np.nan, weather="clear"),
    ]
    features = build_features(_frame(rows), {1: 4})
    preprocessor = make_preprocessor(drop_first=True)
    transformed = preprocessor.fit_transform(features)

    dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    assert dense.shape[0] == len(rows)
    assert np.isfinite(dense).all()
    assert dense.shape[1] > 0


def main() -> None:
    checks = [
        test_feature_generation,
        test_restaurant_join,
        test_frequency_encoding_uses_supplied_dictionary,
        test_missing_and_unseen_restaurant_ids_get_zero,
        test_cyclical_hour_features,
        test_peak_hour_flag,
        test_interaction_and_binned_features,
        test_no_target_leakage,
        test_preprocessing_is_finite_and_keeps_rows,
    ]
    for check in checks:
        check()
        print(f"PASS {check.__name__}")
    print(f"\nAll {len(checks)} feature checks passed.")


if __name__ == "__main__":
    main()

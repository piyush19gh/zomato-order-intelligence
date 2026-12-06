"""
Feature engineering for the Zomato Order Intelligence models.

The single entry point is :func:`build_features`, which is designed to be the
first step of every saved scikit-learn pipeline through::

    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})

Keeping it first means the restaurant-frequency counts (and every later
preprocessing statistic) travel inside the pickled pipeline and are never
recomputed from new data.

Column policy (leakage register)
--------------------------------
Columns excluded from the feature set and why:

* ``order_id`` / ``customer_id`` - identifiers with no generalisable signal.
* ``delivery_time_min`` - the Stage 1 regression target.
* ``cancelled`` - the Stage 2 classification target; an outcome, not known at
  order time for the ETA model.
* ``refund_issued`` - a post-delivery outcome, available only after the order
  has failed or been refunded.
* ``order_ts`` - the raw timestamp is replaced by deterministic calendar
  features (hour, peak flag, cyclical hour); the raw string is not a feature.
* ``restaurant_id`` - replaced by a training-set frequency encoding so the
  model does not memorise arbitrary id values.
* ``is_value_outlier`` - a Part A audit flag derived from training IQR fences;
  it is not a stable production input and is not used for modelling.

Columns kept (and the availability decision required by the assignment):

* ``prep_time_min`` - **kept**. It is the restaurant's expected preparation
  estimate and is known when the ETA is shown to the customer.
* ``rider_load`` - **kept**. It is the current dispatch load visible to the
  system when the estimate is produced.
* ``distance_km``, ``items``, ``order_value_inr``, ``promo_used``,
  ``payment_mode``, ``city``, ``weather`` - all known at order time.
* ``rating``, ``avg_prep_min``, ``price_tier``, ``cuisine`` - joined from the
  restaurant master table, known at order time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
RESTAURANTS_PATH = REPO_ROOT / "data" / "restaurants.csv"

# Engineered numeric features produced by build_features.
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "distance_x_rain",
    "rating",
    "avg_prep_min",
    "price_tier",
]

# Categorical features produced by build_features.
CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns that must never reach the model, with the reason used in the report.
LEAKAGE_REGISTER = [
    ("order_id", "Excluded", "Identifier only; no generalisable signal."),
    ("customer_id", "Excluded", "Identifier only; not a behavioural feature."),
    (
        "delivery_time_min",
        "Excluded",
        "Stage 1 regression target (the value being predicted).",
    ),
    (
        "cancelled",
        "Excluded",
        "Stage 2 target; a post-order outcome unknown when the ETA is shown.",
    ),
    (
        "refund_issued",
        "Excluded",
        "Post-delivery outcome, available only after the order has failed.",
    ),
    (
        "order_ts",
        "Excluded (raw)",
        "Replaced by deterministic hour, peak flag and cyclical hour features.",
    ),
    (
        "restaurant_id",
        "Excluded (raw)",
        "Replaced by a training-set frequency encoding (freq_counts).",
    ),
    (
        "is_value_outlier",
        "Excluded",
        "Part A audit flag derived from training IQR fences; not a stable "
        "production input.",
    ),
    (
        "prep_time_min",
        "Kept",
        "Expected restaurant prep time, known when the ETA is shown.",
    ),
    (
        "rider_load",
        "Kept",
        "Current dispatch load, known when the ETA is shown.",
    ),
]

DISTANCE_BAND_EDGES = [-np.inf, 2.0, 5.0, np.inf]
DISTANCE_BAND_LABELS = ["short", "medium", "long"]

# The single ETA validation split reused by every Stage 1 report figure.
ETA_VALIDATION_TEST_SIZE = 0.2
ETA_VALIDATION_RANDOM_STATE = 42


def eta_validation_split(
    train: pd.DataFrame,
    test_size: float = ETA_VALIDATION_TEST_SIZE,
    random_state: int = ETA_VALIDATION_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return the single 80/20 ETA validation split used throughout Stage 1.

    Stratification is not needed for a regression target. The split is defined
    once here so every ``val_rmse``, the random-forest comparison and XGBoost
    early stopping later use exactly the same rows.
    """
    return train_test_split(
        train, test_size=test_size, random_state=random_state
    )


def load_restaurants(path: Path | str = RESTAURANTS_PATH) -> pd.DataFrame:
    """Load the restaurant master table used for the join in build_features."""
    return pd.read_csv(path)


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """
    Build the model feature frame from raw orders.

    Steps
    -----
    1. Left-join ``restaurants.csv`` on ``restaurant_id``.
    2. Extract ``hour`` from ``order_ts`` and a peak-hour flag (19-21 inclusive).
    3. Encode the hour cyclically with sine and cosine.
    4. Frequency-encode ``restaurant_id`` from ``freq_counts`` (missing id -> 0).
    5. Add an interaction (``distance_km`` x rain indicator) and a binned
       feature (fixed-edge ``distance_band``).

    ``freq_counts`` is ``train["restaurant_id"].value_counts().to_dict()``
    computed once from the Part A training set. The assignment explicitly
    permits this because the counts use no target; the dictionary is then passed
    into the pipeline via ``FunctionTransformer(..., kw_args={"freq_counts": ...})``
    so it travels with the saved pipeline and is never recomputed from new data.
    """
    features = df.copy()

    restaurants = load_restaurants()
    features = features.merge(
        restaurants, on="restaurant_id", how="left", validate="many_to_one"
    )

    timestamps = pd.to_datetime(features["order_ts"])
    features["hour"] = timestamps.dt.hour.astype(float)
    features["is_peak_hour"] = features["hour"].between(19, 21).astype(float)
    features["hour_sin"] = np.sin(2.0 * np.pi * features["hour"] / 24.0)
    features["hour_cos"] = np.cos(2.0 * np.pi * features["hour"] / 24.0)

    features["restaurant_freq"] = (
        features["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )

    rain_indicator = features["weather"].isin(["rain", "heavy_rain"]).astype(float)
    features["distance_x_rain"] = features["distance_km"] * rain_indicator

    distance_band = pd.cut(
        features["distance_km"],
        bins=DISTANCE_BAND_EDGES,
        labels=DISTANCE_BAND_LABELS,
        right=True,
    )
    features["distance_band"] = (
        distance_band.astype("object").where(distance_band.notna(), "missing")
    )

    features["city"] = features["city"].astype("object")
    features["weather"] = features["weather"].astype("object")
    features["payment_mode"] = features["payment_mode"].astype("object")
    features["cuisine"] = features["cuisine"].astype("object")
    features["distance_band"] = features["distance_band"].astype("object")

    return features


def make_preprocessor(drop_first: bool = True) -> ColumnTransformer:
    """
    Build the impute/scale/one-hot column transformer.

    Parameters
    ----------
    drop_first:
        ``True`` for linear-family models (``OneHotEncoder(drop="first")`` so the
        design matrix with an intercept has full column rank). ``False`` for
        tree-based models, which may keep the full one-hot encoding.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def dropped_baseline_categories(preprocessor: ColumnTransformer) -> dict[str, str]:
    """Return the dropped (baseline) category per one-hot variable."""
    encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    baselines: dict[str, str] = {}
    for name, categories in zip(CATEGORICAL_FEATURES, encoder.categories_, strict=True):
        if len(categories):
            baselines[name] = str(categories[0])
    return baselines


def restaurant_frequency_counts(df: pd.DataFrame) -> dict:
    """
    Compute the restaurant frequency dictionary as required by the assignment.

    ``train["restaurant_id"].value_counts().to_dict()`` uses no target, so
    computing it once on the whole Part A training set is acceptable.
    """
    return df["restaurant_id"].value_counts().to_dict()


def make_feature_step(freq_counts: dict) -> FunctionTransformer:
    """
    Return ``build_features`` as the first pipeline step.

    The assignment requires the exact FunctionTransformer pattern so the
    training-set frequency counts travel inside the pickled pipeline:
    ``FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})``.
    """
    return FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})

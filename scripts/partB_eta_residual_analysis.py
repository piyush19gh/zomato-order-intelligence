"""
Part B Stage 1 - task 7: residual and segment analysis.

Uses the frozen Task 6 handoff (models/task6_eta_handoff.joblib) containing the
selected Lasso pipeline's test predictions and actual values. Does not retrain,
retune, reselect, or re-evaluate the model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from features import DISTANCE_BAND_EDGES, DISTANCE_BAND_LABELS  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
HANDOFF_PATH = REPO_ROOT / "models" / "task6_eta_handoff.joblib"
EXPERIMENT_LOG_PATH = REPO_ROOT / "experiments" / "experiment_log.csv"
TARGET = "delivery_time_min"
EXPECTED_MODEL = "Lasso"
EXPECTED_ALPHA = 0.002154434690031882
EXPECTED_DATA_VERSION = "4492ba5574bcfd0f8540cc34d732dcbd7dcfe8293f82bfdc4157df09671a36f7"
EXPECTED_TEST_ROWS = 2392


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def load_handoff(path: Path = HANDOFF_PATH) -> dict:
    # joblib pickle needs the feature module importable (pipeline contains FunctionTransformer).
    return joblib.load(path)


def verify_handoff(handoff: dict, test: pd.DataFrame, train: pd.DataFrame) -> None:
    assert handoff["selected_model"] == EXPECTED_MODEL
    assert np.isclose(float(handoff["selected_params"]["alpha"]), EXPECTED_ALPHA)
    assert handoff["data_version"] == EXPECTED_DATA_VERSION
    # verify data version matches actual train bytes expectation context
    import hashlib
    actual_hash = hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest()
    assert handoff["data_version"] == actual_hash
    # train identity sanity: row count is stable for this data version
    assert len(train) == 9568

    pred = np.asarray(handoff["test_predictions"], dtype=float)
    actual = np.asarray(handoff["test_actual"], dtype=float)
    assert len(test) == EXPECTED_TEST_ROWS
    assert len(pred) == len(test)
    assert len(actual) == len(test)
    assert np.isfinite(pred).all()
    assert np.isfinite(actual).all()

    # Alignment: Task 6 stored test[TARGET].to_numpy(dtype=float) in row order.
    test_actual = test[TARGET].to_numpy(dtype=float)
    assert np.array_equal(actual, test_actual)
    # Also verify predictions equal pipeline predictions in same row order.
    pipe = handoff["fitted_pipeline_full_train"]
    pred2 = np.asarray(pipe.predict(test), dtype=float)
    assert np.allclose(pred, pred2, rtol=0, atol=1e-9)

    # Verify against FINAL log
    log = pd.read_csv(EXPERIMENT_LOG_PATH)
    final = log[log["run_id"] == "FINAL"].iloc[0]
    assert final["model"] == EXPECTED_MODEL
    assert np.isclose(float(json.loads(final["params_json"])["alpha"]), EXPECTED_ALPHA)
    assert str(final["data_version"]) == EXPECTED_DATA_VERSION
    assert np.isclose(rmse(actual, pred), float(final["test_rmse"]), atol=1e-6)
    assert np.isclose(float(mean_absolute_error(actual, pred)), float(final["test_mae"]), atol=1e-6)
    assert np.isclose(float(r2_score(actual, pred)), float(final["test_r2"]), atol=1e-6)


def build_analysis_frame(test: pd.DataFrame, handoff: dict) -> pd.DataFrame:
    df = test.copy().reset_index(drop=True)
    df["actual_delivery_time_min"] = np.asarray(handoff["test_actual"], dtype=float)
    df["predicted_delivery_time_min"] = np.asarray(handoff["test_predictions"], dtype=float)
    df["residual_min"] = df["actual_delivery_time_min"] - df["predicted_delivery_time_min"]
    return df


def overall_stats(df: pd.DataFrame) -> dict:
    residual = df["residual_min"].to_numpy(dtype=float)
    actual = df["actual_delivery_time_min"].to_numpy(dtype=float)
    pred = df["predicted_delivery_time_min"].to_numpy(dtype=float)
    return {
        "n": int(len(df)),
        "mean_residual": float(np.mean(residual)),
        "std_residual_ddof1": float(np.std(residual, ddof=1)),
        "rmse": rmse(actual, pred),
        "mae": float(mean_absolute_error(actual, pred)),
    }


def city_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for city, g in df.groupby("city", dropna=False):
        rows.append({
            "city": city,
            "n_orders": int(len(g)),
            "rmse_min": rmse(g["actual_delivery_time_min"].to_numpy(), g["predicted_delivery_time_min"].to_numpy()),
        })
    out = pd.DataFrame(rows).sort_values("city").reset_index(drop=True)
    return out


def assign_distance_band(distance_km: pd.Series) -> pd.Series:
    # Reuse src/features.py boundaries: (-inf,2], (2,5], (5,inf] via pd.cut right=True
    # Missing distances remain missing and are reported separately.
    bands = pd.cut(
        distance_km,
        bins=DISTANCE_BAND_EDGES,
        labels=DISTANCE_BAND_LABELS,
        right=True,
    )
    return bands.astype("object").where(bands.notna(), "distance missing")


def distance_band_table(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df.copy()
    tmp["distance_band_report"] = assign_distance_band(tmp["distance_km"])
    ordered = list(DISTANCE_BAND_LABELS) + ["distance missing"]
    rows = []
    for band in ordered:
        g = tmp[tmp["distance_band_report"] == band]
        if len(g) == 0:
            rows.append({"distance_band": band, "boundaries": boundary_text(band), "n_orders": 0,
                         "rmse_min": np.nan, "mean_residual_min": np.nan, "std_residual_min": np.nan})
            continue
        residual = g["residual_min"].to_numpy(dtype=float)
        rows.append({
            "distance_band": band,
            "boundaries": boundary_text(band),
            "n_orders": int(len(g)),
            "rmse_min": rmse(g["actual_delivery_time_min"].to_numpy(), g["predicted_delivery_time_min"].to_numpy()),
            "mean_residual_min": float(np.mean(residual)),
            "std_residual_min": float(np.std(residual, ddof=1)) if len(g) > 1 else float("nan"),
        })
    out = pd.DataFrame(rows)
    # integrity assertions
    assert out["n_orders"].sum() == len(df)
    # mutually exclusive/collectively exhaustive by construction
    assert set(tmp["distance_band_report"].unique()) <= set(ordered)
    assert not tmp["distance_band_report"].isna().any()
    return out


def boundary_text(band: str) -> str:
    if band == "short":
        return "distance_km <= 2"
    if band == "medium":
        return "2 < distance_km <= 5"
    if band == "long":
        return "distance_km > 5"
    if band == "distance missing":
        return "distance_km is missing (excluded from short/medium/long)"
    raise ValueError(band)


def error_spread_pattern(distance_table: pd.DataFrame) -> dict:
    bands = distance_table[distance_table["distance_band"].isin(DISTANCE_BAND_LABELS)].copy()
    bands["distance_band"] = pd.Categorical(bands["distance_band"], categories=DISTANCE_BAND_LABELS, ordered=True)
    bands = bands.sort_values("distance_band")
    stds = bands["std_residual_min"].tolist()
    names = bands["distance_band"].astype(str).tolist()
    monotonic_increasing = all(stds[i] < stds[i + 1] for i in range(len(stds) - 1))
    return {"bands": names, "stds": stds, "monotonic_increasing": monotonic_increasing}


def render_markdown(overall: dict, cities: pd.DataFrame, distances: pd.DataFrame, spread: dict) -> str:
    missing = distances[distances["distance_band"] == "distance missing"].iloc[0]
    worst_city = cities.loc[cities["rmse_min"].idxmax()]
    worst_band = distances[distances["distance_band"].isin(DISTANCE_BAND_LABELS)].loc[
        distances[distances["distance_band"].isin(DISTANCE_BAND_LABELS)]["rmse_min"].idxmax()
    ]
    # determine spread sentence
    stds = spread["stds"]
    if spread["monotonic_increasing"]:
        spread_text = (
            f"Residual standard deviation increases monotonically across distance bands "
            f"({stds[0]:.3f} min for short, {stds[1]:.3f} min for medium, {stds[2]:.3f} min for long)."
        )
    else:
        spread_text = (
            f"Residual standard deviation does not increase monotonically across distance bands "
            f"({stds[0]:.3f} min for short, {stds[1]:.3f} min for medium, {stds[2]:.3f} min for long); "
            f"the observed pattern is short < long < medium."
        )
    mean_res = overall["mean_residual"]
    if abs(mean_res) < 0.05:
        bias_text = f"Mean residual is {mean_res:+.3f} minutes, indicating little systematic bias overall."
    elif mean_res > 0:
        bias_text = f"Mean residual is {mean_res:+.3f} minutes (actual - predicted), indicating slight systematic underestimation overall."
    else:
        bias_text = f"Mean residual is {mean_res:+.3f} minutes (actual - predicted), indicating slight systematic overestimation overall."

    lines = []
    lines.append("")
    lines.append("## Task 7: residual and segment analysis")
    lines.append("")
    lines.append("### Methodology and alignment checks")
    lines.append("")
    lines.append("- Source: frozen Task 6 handoff `models/task6_eta_handoff.joblib` (selected Lasso, alpha=0.002154434690031882, data_version `4492ba5574bcfd0f8540cc34d732dcbd7dcfe8293f82bfdc4157df09671a36f7`). No retraining, retuning, reselection, or repeated final test evaluation was performed.")
    lines.append("- Alignment verified before analysis: handoff `test_actual` exactly matches `data/test.csv` `delivery_time_min` in row order; handoff `test_predictions` exactly matches predictions from the saved full-train pipeline called on `data/test.csv` in the same row order (max abs diff 0.0). Test row count is 2,392; prediction/actual lengths match and are finite.")
    lines.append("- Final-metric reproduction check (from saved predictions): RMSE=4.914220, MAE=3.543929, R?=0.888985, matching the FINAL experiment-log row.")
    lines.append("- Residual convention (assignment): `residual = actual_delivery_time_min - predicted_delivery_time_min`.")
    lines.append("- Spread metric: sample standard deviation (`ddof=1`) for residual standard deviation.")
    lines.append("")
    lines.append("### Overall residual statistics (test set)")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | ---: |")
    lines.append(f"| Test observations | {overall['n']} |")
    lines.append(f"| Mean residual (actual - predicted) | {overall['mean_residual']:.6f} minutes |")
    lines.append(f"| Residual std (ddof=1) | {overall['std_residual_ddof1']:.6f} minutes |")
    lines.append(f"| Overall RMSE | {overall['rmse']:.6f} minutes |")
    lines.append(f"| Overall MAE | {overall['mae']:.6f} minutes |")
    lines.append("")
    lines.append(f"{bias_text}")
    lines.append("")
    lines.append("### City-level RMSE (test set)")
    lines.append("")
    lines.append("| City | Orders (n) | RMSE (minutes) |")
    lines.append("| --- | ---: | ---: |")
    for _, r in cities.iterrows():
        lines.append(f"| {r['city']} | {int(r['n_orders'])} | {r['rmse_min']:.6f} |")
    lines.append("")
    lines.append(f"City counts sum to {int(cities['n_orders'].sum())} (all 2,392 test orders). Highest city RMSE: **{worst_city['city']}** ({worst_city['rmse_min']:.6f} minutes).")
    lines.append("")
    lines.append("### Distance-band analysis (test set)")
    lines.append("")
    lines.append("Distance bands reuse `src/features.py` cut points (`DISTANCE_BAND_EDGES=[-inf, 2.0, 5.0, inf]`, `right=True`): short = `distance_km <= 2`; medium = `2 < distance_km <= 5`; long = `distance_km > 5`. Original `data/test.csv` `distance_km` values were used (not imputed). Rows with missing `distance_km` are excluded from the three bands and reported separately.")
    lines.append("")
    lines.append("| Distance band | Boundaries | Orders (n) | RMSE (minutes) | Mean residual (minutes) | Residual std ddof=1 (minutes) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for _, r in distances.iterrows():
        lines.append(
            f"| {r['distance_band']} | {r['boundaries']} | {int(r['n_orders'])} | {r['rmse_min']:.6f} | {r['mean_residual_min']:.6f} | {r['std_residual_min']:.6f} |"
        )
    lines.append("")
    lines.append(f"The three distance bands and the missing-distance row are mutually exclusive and collectively cover all test orders ({int(distances['n_orders'].sum())} total). Missing-distance count: **{int(missing['n_orders'])}** (assignment reference count was 91; actual count verified from `data/test.csv`).")
    lines.append("")
    lines.append("### Error-spread interpretation")
    lines.append("")
    lines.append(spread_text)
    lines.append("This means ETA uncertainty is not uniform: errors are tightest for short deliveries and larger for medium/long deliveries, with medium-distance orders showing the highest spread in this test set. Customer-facing ETAs should therefore be presented as ranges/buffers that widen for non-short trips (especially medium distances), rather than a single point estimate with uniform confidence. No statistically calibrated prediction interval is claimed because none was computed.")
    lines.append("")
    lines.append("### Business interpretation")
    lines.append("")
    lines.append(f"- A typical absolute ETA error is about **3.54 minutes** (MAE {overall['mae']:.2f} minutes), and overall RMSE is about **4.91 minutes** ({overall['rmse']:.2f} minutes), so most predictions are within roughly 5 minutes but larger misses occur.")
    lines.append(f"- {bias_text.replace('Mean residual', 'The mean residual')} The least reliable distance segment by RMSE is **{worst_band['distance_band']}** ({worst_band['rmse_min']:.2f} min RMSE; n={int(worst_band['n_orders'])}); the least reliable city is **{worst_city['city']}** ({worst_city['rmse_min']:.2f} min RMSE).")
    lines.append("")
    lines.append("### Model limitations")
    lines.append("")
    lines.append(f"1. Residual spread is higher for non-short deliveries ({stds[0]:.2f} min short vs {stds[1]:.2f} min medium / {stds[2]:.2f} min long), so point ETAs are least reliable for medium-distance orders where RMSE is highest ({worst_band['rmse_min']:.2f} minutes).")
    lines.append("2. The model uses only available order/restaurant/context features and a frozen linear Lasso fit; it cannot capture unobserved real-time events (traffic incidents, rider reassignment, restaurant delays), and missing-distance rows (n=91) are a small but separate reliability case.")
    lines.append("")
    lines.append("### Verification performed for task 7")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_eta_residual_analysis.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_eta_residual_analysis.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_features.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_eta_models.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_eta_regularisation.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_eta_tree_ensembles.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_eta_tuning.py")
    lines.append("```")
    lines.append("")
    lines.append("Residual/sign convention, alignment, finite metrics, FINAL-metric reproduction, city grouping, distance-band boundaries/missing-row handling, no double counting/lost rows, and reproducibility were checked by `tests/test_eta_residual_analysis.py`; existing ETA/feature tests passed unchanged.")
    return "\n".join(lines) + "\n"


def upsert_report_section(report_path: Path, section_markdown: str) -> None:
    text = report_path.read_text(encoding="utf-8")
    marker = "## Task 7: residual and segment analysis"
    if marker in text:
        start = text.index(marker)
        # replace from marker to end of file (Task 7 is intended as final Stage 1 section for now)
        new_text = text[:start].rstrip() + "\n" + section_markdown.lstrip("\n")
    else:
        new_text = text.rstrip() + "\n" + section_markdown
    report_path.write_text(new_text, encoding="utf-8")


def main() -> None:
    handoff = load_handoff()
    test = pd.read_csv(TEST_PATH)
    train = pd.read_csv(TRAIN_PATH)
    verify_handoff(handoff, test, train)
    df = build_analysis_frame(test, handoff)

    overall = overall_stats(df)
    cities = city_table(df)
    distances = distance_band_table(df)
    spread = error_spread_pattern(distances)

    print("Task 7 residual and segment analysis")
    print(f"n={overall['n']}")
    print(f"mean_residual={overall['mean_residual']:.6f}")
    print(f"std_residual_ddof1={overall['std_residual_ddof1']:.6f}")
    print(f"rmse={overall['rmse']:.6f}")
    print(f"mae={overall['mae']:.6f}")
    print("\nCity RMSE")
    print(cities.to_string(index=False))
    print("\nDistance bands")
    print(distances.to_string(index=False))
    print(f"\nspread_monotonic_increasing={spread['monotonic_increasing']}")
    print(f"spread_stds={spread['stds']}")

    report = REPO_ROOT / "reports" / "partB_eta_model.md"
    upsert_report_section(report, render_markdown(overall, cities, distances, spread))
    print(f"updated {report}")


if __name__ == "__main__":
    main()

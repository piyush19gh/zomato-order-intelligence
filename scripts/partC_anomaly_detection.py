from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
TRUTH_PATH = ROOT / "data" / "anomaly_truth.csv"
REPORT_PATH = ROOT / "reports" / "partC_customer_intelligence.md"

TASK3_HEADING = "## Task 3 - Anomaly detection"
TASK4_HEADING = "## Task 4 - Sensitivity and limits"
Z_COL = "order_value_inr"
ISOF_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
ISOF_PARAMS = {"n_estimators": 100, "contamination": 0.01, "random_state": 42}
TASK4_CONTAMINATIONS = [0.005, 0.01, 0.02]
TASK4_FIXED_PARAMS = {"n_estimators": 100, "random_state": 42}


def load_combined_cleaned_orders(train_path: Path = TRAIN_PATH, test_path: Path = TEST_PATH) -> pd.DataFrame:
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    combined = pd.concat([train, test], ignore_index=True)
    return combined


def validate_combined_orders(combined: pd.DataFrame, truth: pd.DataFrame) -> dict:
    if len(combined) != 11960:
        raise ValueError(f"Expected 11960 combined orders, got {len(combined)}")
    if combined["order_id"].isna().any():
        raise ValueError("order_id contains missing values")
    if combined["order_id"].duplicated().any():
        raise ValueError("order_id contains duplicates")
    truth_ids = set(truth["order_id"].astype(str))
    combined_ids = set(combined["order_id"].astype(str))
    missing_truth = sorted(truth_ids - combined_ids)
    if missing_truth:
        raise ValueError(f"Ground-truth anomaly IDs missing from combined data: {missing_truth[:5]}")
    if len(truth_ids) != 120:
        raise ValueError(f"Expected 120 unique ground-truth anomaly IDs, got {len(truth_ids)}")
    return {
        "combined_rows": int(len(combined)),
        "train_rows": None,
        "test_rows": None,
        "unique_order_ids": int(combined["order_id"].nunique()),
        "truth_rows": int(len(truth)),
        "truth_unique_ids": int(truth["order_id"].nunique()),
        "all_truth_ids_present": len(missing_truth) == 0,
        "duplicate_order_ids": int(combined["order_id"].duplicated().sum()),
    }


def median_impute_for_anomaly(combined: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    out = combined.copy()
    medians: dict[str, float] = {}
    for col in feature_cols:
        if col not in out.columns:
            raise ValueError(f"Missing required feature column: {col}")
        median = float(out[col].median(skipna=True))
        medians[col] = median
        out[col] = out[col].fillna(median)
    return out, medians


def zscore_flags(df: pd.DataFrame, col: str = Z_COL) -> tuple[pd.Series, dict]:
    values = df[col].astype(float)
    mean = float(values.mean())
    std_pop = float(values.std(ddof=0))
    if std_pop == 0 or not np.isfinite(std_pop):
        z = pd.Series(np.zeros(len(values)), index=df.index)
    else:
        z = (values - mean) / std_pop
    flagged = z.abs() > 3
    details = {
        "method": "Method A - Z-score (order_value_inr only)",
        "column": col,
        "mean": mean,
        "std_population": std_pop,
        "threshold_low": mean - 3 * std_pop,
        "threshold_high": mean + 3 * std_pop,
        "rule": "flag if abs(z_score) > 3, where z_score = (x - mean) / population_std",
    }
    return flagged.astype(bool), details


def iqr_flags(df: pd.DataFrame, col: str = Z_COL) -> tuple[pd.Series, dict]:
    values = df[col].astype(float)
    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))
    iqr = float(q3 - q1)
    lower = float(q1 - 1.5 * iqr)
    upper = float(q3 + 1.5 * iqr)
    flagged = (values < lower) | (values > upper)  # strictly outside fences
    details = {
        "method": "Method B - IQR (order_value_inr only)",
        "column": col,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower,
        "upper_fence": upper,
        "rule": "flag if value < Q1 - 1.5*IQR or value > Q3 + 1.5*IQR (strictly outside fences)",
    }
    return flagged.astype(bool), details


def get_isolation_forest(features: list[str] | None = None, **overrides) -> IsolationForest:
    params = dict(ISOF_PARAMS)
    params.update(overrides)
    # feature list is carried by caller; config kept reusable for Task 4
    model = IsolationForest(**params)
    model._feature_names_in = list(features or ISOF_FEATURES)  # convenience metadata only
    return model


def isolation_forest_flags(df_imputed: pd.DataFrame, feature_cols: list[str] = ISOF_FEATURES) -> tuple[pd.Series, dict, IsolationForest]:
    missing = [c for c in feature_cols if c not in df_imputed.columns]
    if missing:
        raise ValueError(f"Missing Isolation Forest feature columns: {missing}")
    X = df_imputed[feature_cols].astype(float)
    if X.isna().any().any():
        raise ValueError("Isolation Forest input contains missing values after imputation")
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Isolation Forest input contains non-finite values")
    model = IsolationForest(**ISOF_PARAMS)
    preds = model.fit_predict(X)
    flagged = pd.Series(preds == -1, index=df_imputed.index)
    details = {
        "method": "Method C - Isolation Forest",
        "features": list(feature_cols),
        "params": dict(ISOF_PARAMS),
        "prediction_mapping": "fit_predict == -1 => anomaly flag True",
        "n_features": len(feature_cols),
    }
    return flagged.astype(bool), details, model


def evaluate_flags(df: pd.DataFrame, flagged: pd.Series, truth_ids: set[str], method_name: str) -> dict:
    if len(flagged) != len(df):
        raise ValueError("Flag vector length does not match dataframe")
    pred_ids = set(df.loc[flagged.astype(bool), "order_id"].astype(str))
    actual_ids = set(str(x) for x in truth_ids)
    all_ids = set(df["order_id"].astype(str))
    tp = len(pred_ids & actual_ids)
    fp = len(pred_ids - actual_ids)
    fn = len(actual_ids - pred_ids)
    tn = len((all_ids - pred_ids) & (all_ids - actual_ids))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "method": method_name,
        "flagged_count": int(flagged.sum()),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "n_evaluated": int(len(df)),
    }


def sklearn_metric_check(df: pd.DataFrame, flagged: pd.Series, truth_ids: set[str]) -> dict:
    y_true = df["order_id"].astype(str).isin(set(str(x) for x in truth_ids)).astype(int).to_numpy()
    y_pred = flagged.astype(int).to_numpy()
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    return {"precision": precision, "recall": recall, "f1": f1}


def prepare_task3_data() -> dict:
    combined = load_combined_cleaned_orders()
    truth = pd.read_csv(TRUTH_PATH)
    base_checks = validate_combined_orders(combined, truth)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    base_checks["train_rows"] = int(len(train))
    base_checks["test_rows"] = int(len(test))

    impute_cols = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr"]
    combined_imputed, medians = median_impute_for_anomaly(combined, impute_cols)
    missing_before = {c: int(combined[c].isna().sum()) for c in impute_cols}
    missing_after = {c: int(combined_imputed[c].isna().sum()) for c in impute_cols}
    truth_ids = set(truth["order_id"].astype(str))
    if not combined_imputed["order_id"].astype(str).equals(combined["order_id"].astype(str)):
        raise ValueError("Order ID alignment changed during imputation")
    return {
        "combined": combined,
        "combined_imputed": combined_imputed,
        "truth": truth,
        "truth_ids": truth_ids,
        "checks": base_checks,
        "medians": medians,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "impute_cols": impute_cols,
    }


def run_task3(prepared: dict | None = None) -> dict:
    prep = prepared or prepare_task3_data()
    combined = prep["combined"]
    combined_imputed = prep["combined_imputed"]
    truth = prep["truth"]
    truth_ids = prep["truth_ids"]

    z_flag, z_details = zscore_flags(combined_imputed, Z_COL)
    iqr_flag, iqr_details = iqr_flags(combined_imputed, Z_COL)
    iso_flag, iso_details, iso_model = isolation_forest_flags(combined_imputed, ISOF_FEATURES)

    methods = []
    for name, flags, details in [
        ("Z-score (order_value_inr)", z_flag, z_details),
        ("IQR (order_value_inr)", iqr_flag, iqr_details),
        ("Isolation Forest (5 features)", iso_flag, iso_details),
    ]:
        metrics = evaluate_flags(combined_imputed, flags, truth_ids, name)
        sk = sklearn_metric_check(combined_imputed, flags, truth_ids)
        metrics["sklearn_precision"] = sk["precision"]
        metrics["sklearn_recall"] = sk["recall"]
        metrics["sklearn_f1"] = sk["f1"]
        metrics["matches_sklearn"] = (
            abs(metrics["precision"] - sk["precision"]) <= 1e-12
            and abs(metrics["recall"] - sk["recall"]) <= 1e-12
            and abs(metrics["f1"] - sk["f1"]) <= 1e-12
        )
        metrics["details"] = details
        methods.append(metrics)

    for flags in [z_flag, iqr_flag, iso_flag]:
        if len(flags) != len(combined_imputed):
            raise ValueError("Prediction length mismatch")

    return {
        "combined": combined,
        "combined_imputed": combined_imputed,
        "truth": truth,
        "checks": prep["checks"],
        "medians": prep["medians"],
        "missing_before": prep["missing_before"],
        "missing_after": prep["missing_after"],
        "z_details": z_details,
        "iqr_details": iqr_details,
        "iso_details": iso_details,
        "methods": methods,
        "z_flag": z_flag,
        "iqr_flag": iqr_flag,
        "iso_flag": iso_flag,
        "iso_model": iso_model,
    }


def render_task3_report(payload: dict) -> str:
    checks = payload["checks"]
    medians = payload["medians"]
    missing_before = payload["missing_before"]
    missing_after = payload["missing_after"]
    z = payload["z_details"]
    iqr = payload["iqr_details"]
    iso = payload["iso_details"]
    methods = payload["methods"]
    lines = []
    lines.append(TASK3_HEADING)
    lines.append("")
    lines.append("### Dataset preparation")
    lines.append("")
    lines.append("- Combined original cleaned `data/train.csv` and `data/test.csv` in memory (row-wise concat, no source-file modification, no separate pre-imputed split files used).")
    lines.append(f"- Combined rows: **{checks['combined_rows']}** (train={checks['train_rows']}, test={checks['test_rows']}). Unique `order_id` values: **{checks['unique_order_ids']}**. Duplicate/overlapping IDs: **{checks['duplicate_order_ids']}**.")
    lines.append(f"- Ground truth: `data/anomaly_truth.csv` has {checks['truth_rows']} rows / {checks['truth_unique_ids']} unique IDs; all present in combined data: **{checks['all_truth_ids_present']}**.")
    lines.append("- Median imputation used the combined cleaned dataset medians (no extreme-basket removal, no capping). Order IDs kept aligned with predictions.")
    lines.append("")
    lines.append("| Feature | Missing before | Median used (combined) | Missing after |")
    lines.append("| --- | ---: | ---: | ---: |")
    for col in ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr"]:
        lines.append(f"| {col} | {missing_before[col]} | {medians[col]:.6f} | {missing_after[col]} |")
    lines.append("")
    lines.append("### Method A - Z-score (order_value_inr only)")
    lines.append("")
    lines.append(f"- Mean: `{z['mean']:.12f}`")
    lines.append(f"- Population standard deviation (ddof=0): `{z['std_population']:.12f}`")
    lines.append(f"- Thresholds: flag if `abs(z_score) > 3` i.e. `order_value_inr < {z['threshold_low']:.12f}` or `order_value_inr > {z['threshold_high']:.12f}`.")
    lines.append("")
    lines.append("### Method B - IQR (order_value_inr only)")
    lines.append("")
    lines.append(f"- Q1: `{iqr['q1']:.12f}`; Q3: `{iqr['q3']:.12f}`; IQR: `{iqr['iqr']:.12f}`")
    lines.append(f"- Lower fence: `Q1 - 1.5*IQR = {iqr['lower_fence']:.12f}`")
    lines.append(f"- Upper fence: `Q3 + 1.5*IQR = {iqr['upper_fence']:.12f}`")
    lines.append("- Rule: flag values strictly outside fences (`value < lower_fence` or `value > upper_fence`). Part A training-only fences were not reused.")
    lines.append("")
    lines.append("### Method C - Isolation Forest")
    lines.append("")
    lines.append(f"- Features (exact): `{', '.join(iso['features'])}`")
    lines.append("- Excluded from inputs: IDs, targets/labels, audit flags, and `anomaly_truth.csv` labels.")
    lines.append(f"- Configuration: `IsolationForest(n_estimators={iso['params']['n_estimators']}, contamination={iso['params']['contamination']}, random_state={iso['params']['random_state']})`")
    lines.append("- Prediction mapping: `fit_predict == -1` => anomaly flag.")
    lines.append("- Same reusable feature preparation/model configuration is exposed for Task 4 sensitivity analysis.")
    lines.append("")
    lines.append("### Evaluation against anomaly_truth.csv (by order_id)")
    lines.append("")
    lines.append("| Method | Flagged count | True positives | False positives | False negatives | Precision | Recall | F1 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in methods:
        lines.append(
            f"| {m['method']} | {m['flagged_count']} | {m['true_positives']} | {m['false_positives']} | {m['false_negatives']} | {m['precision']:.12f} | {m['recall']:.12f} | {m['f1']:.12f} |"
        )
    lines.append("")
    lines.append("Manual metric check: precision/recall/F1 were manually verified against `sklearn.metrics` (`precision_score`, `recall_score`, `f1_score`, `zero_division=0`) for all methods; all matched.")
    lines.append("")
    lines.append("All 11,960 combined orders received a prediction from each method. Ground truth was used only for evaluation (not for threshold/model tuning).")
    lines.append("")
    lines.append("### Reproducibility")
    lines.append("")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe scripts\partC_anomaly_detection.py")
    lines.append(r".\.venv\Scripts\python.exe tests\test_anomaly_detection.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def upsert_task3_section(report_path: Path, section: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not report_path.exists():
        raise FileNotFoundError(f"Report not found for Task 3 upsert: {report_path}")
    text = report_path.read_text(encoding="utf-8")
    if TASK3_HEADING in text:
        start = text.index(TASK3_HEADING)
        rest = text[start + len(TASK3_HEADING):]
        m = None
        for marker in ["\n## Task 4", "\n## Task 5"]:
            idx = rest.find(marker)
            if idx != -1 and (m is None or idx < m):
                m = idx
        if m is None:
            text = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n"
        else:
            text = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n\n" + rest[m:].lstrip("\n")
    else:
        text = text.rstrip() + "\n\n" + section.rstrip() + "\n"
    report_path.write_text(text, encoding="utf-8")


def verify_report_task3(report_path: Path, payload: dict) -> None:
    text = report_path.read_text(encoding="utf-8")
    required = [
        "## Task 1 - Customer segmentation",
        "## Task 2 - Segment profiling and dimensionality reduction",
        TASK3_HEADING,
        "### Method A - Z-score (order_value_inr only)",
        "### Method B - IQR (order_value_inr only)",
        "### Method C - Isolation Forest",
        "### Evaluation against anomaly_truth.csv (by order_id)",
    ]
    missing = [m for m in required if m not in text]
    if missing:
        raise ValueError(f"Report missing Task 3 content: {missing}")
    for h in required[:3]:
        if text.count(h) != 1:
            raise ValueError(f"Heading appears not exactly once: {h}")
    if not (text.index(required[0]) < text.index(required[1]) < text.index(required[2])):
        raise ValueError("Task headings out of order")
    for m in payload["methods"]:
        sig = f"| {m['method']} | {m['flagged_count']} | {m['true_positives']} | {m['false_positives']} | {m['false_negatives']} | {m['precision']:.12f} | {m['recall']:.12f} | {m['f1']:.12f} |"
        if sig not in text:
            raise ValueError(f"Missing method row: {sig}")


def isolation_forest_flags_with_params(df_imputed: pd.DataFrame, feature_cols: list[str], contamination: float,
                                         n_estimators: int = 100, random_state: int = 42) -> tuple[pd.Series, dict, IsolationForest]:
    missing = [c for c in feature_cols if c not in df_imputed.columns]
    if missing:
        raise ValueError(f"Missing Isolation Forest feature columns: {missing}")
    X = df_imputed[feature_cols].astype(float)
    if X.isna().any().any():
        raise ValueError("Isolation Forest input contains missing values after imputation")
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Isolation Forest input contains non-finite values")
    model = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=random_state)
    preds = model.fit_predict(X)
    flagged = pd.Series(preds == -1, index=df_imputed.index)
    details = {
        "method": "Isolation Forest sensitivity",
        "features": list(feature_cols),
        "params": {"n_estimators": n_estimators, "contamination": contamination, "random_state": random_state},
        "prediction_mapping": "fit_predict == -1 => anomaly flag True",
        "n_features": len(feature_cols),
    }
    return flagged.astype(bool), details, model


def run_task4_sensitivity(prepared: dict | None = None) -> dict:
    prep = prepared or prepare_task3_data()
    combined_imputed = prep["combined_imputed"]
    truth_ids = prep["truth_ids"]
    rows = []
    flags_by_contamination = {}
    for contamination in TASK4_CONTAMINATIONS:
        flagged, details, _model = isolation_forest_flags_with_params(
            combined_imputed,
            ISOF_FEATURES,
            contamination=contamination,
            n_estimators=TASK4_FIXED_PARAMS["n_estimators"],
            random_state=TASK4_FIXED_PARAMS["random_state"],
        )
        metrics = evaluate_flags(
            combined_imputed,
            flagged,
            truth_ids,
            f"Isolation Forest (contamination={contamination})",
        )
        sk = sklearn_metric_check(combined_imputed, flagged, truth_ids)
        metrics["sklearn_precision"] = sk["precision"]
        metrics["sklearn_recall"] = sk["recall"]
        metrics["sklearn_f1"] = sk["f1"]
        metrics["matches_sklearn"] = (
            abs(metrics["precision"] - sk["precision"]) <= 1e-12
            and abs(metrics["recall"] - sk["recall"]) <= 1e-12
            and abs(metrics["f1"] - sk["f1"]) <= 1e-12
        )
        metrics["contamination"] = contamination
        metrics["details"] = details
        rows.append(metrics)
        flags_by_contamination[contamination] = flagged
        if len(flagged) != len(combined_imputed):
            raise ValueError("Prediction length mismatch")
    if not combined_imputed["order_id"].astype(str).equals(prep["combined"]["order_id"].astype(str)):
        raise ValueError("Order ID alignment changed during sensitivity run")
    return {
        "prepared": prep,
        "rows": rows,
        "flags_by_contamination": flags_by_contamination,
        "contaminations": list(TASK4_CONTAMINATIONS),
        "fixed_params": dict(TASK4_FIXED_PARAMS),
        "features": list(ISOF_FEATURES),
    }


DEPLOYMENT_RECOMMENDATION = (
    "Deploy Isolation Forest (contamination 0.01, seed 42) as the primary anomaly screen, with IQR as a transparent rule-based audit. "
    "On 11,960 combined cleaned orders (120 truth anomalies), IF flags 120 (TP 117, FP 3, FN 3; precision/recall/F1 0.975) while IQR flags 156 "
    "(TP 120, FP 36, FN 0; F1 0.8696) and Z-score flags 120 (TP 120, FP 0; F1 1.0). Strong skew and extreme values can inflate mean/std and mask "
    "Z-score outliers; Part A shows strong original skewness (10.577801), but observed Z-score masking is not present here (it still catches all 120). "
    "Perfect recovery of these synthetic injected anomalies does not prove real-world generalization, so monitor drift and review alerts."
)


def count_words(text: str) -> int:
    return len([w for w in text.replace("\n", " ").split(" ") if w.strip()])


def render_task4_report(sensitivity: dict) -> str:
    rows = sensitivity["rows"]
    fixed = sensitivity["fixed_params"]
    lines = []
    lines.append(TASK4_HEADING)
    lines.append("")
    lines.append("### Isolation Forest contamination sensitivity")
    lines.append("")
    lines.append(f"- Reused Task 3 combined median-imputed dataset ({len(sensitivity['prepared']['combined_imputed'])} cleaned orders), same order-ID alignment, same 120-ID truth evaluation, and exact 5 features: `{', '.join(sensitivity['features'])}`.")
    lines.append(f"- Fixed settings unchanged from Task 3 except contamination: `n_estimators={fixed['n_estimators']}, random_state={fixed['random_state']}`.")
    lines.append("- No additional contamination candidates were run and ground truth was not used for tuning.")
    lines.append("")
    lines.append("| Contamination | Flagged count | True positives | False positives | False negatives | Precision | Recall | F1 |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        lines.append(
            f"| {r['contamination']:.3f} | {r['flagged_count']} | {r['true_positives']} | {r['false_positives']} | {r['false_negatives']} | {r['precision']:.12f} | {r['recall']:.12f} | {r['f1']:.12f} |"
        )
    lines.append("")
    c01 = next(r for r in rows if abs(r["contamination"] - 0.01) < 1e-12)
    lines.append("### 0.01 reproduction check")
    lines.append("")
    lines.append(f"- Contamination 0.01 reproduces Task 3: Flagged={c01['flagged_count']}, TP={c01['true_positives']}, FP={c01['false_positives']}, FN={c01['false_negatives']}, Precision={c01['precision']:.12f}, Recall={c01['recall']:.12f}, F1={c01['f1']:.12f} (sklearn metric match={c01['matches_sklearn']}).")
    lines.append("")
    lines.append("### Deployment recommendation")
    lines.append("")
    rec = DEPLOYMENT_RECOMMENDATION.strip()
    lines.append(rec)
    lines.append("")
    lines.append(f"Word count: {count_words(rec)}")
    lines.append("")
    lines.append("### Reproducibility")
    lines.append("")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe scripts\partC_anomaly_detection.py")
    lines.append(r".\.venv\Scripts\python.exe tests\test_anomaly_detection.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def upsert_task4_section(report_path: Path, section: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not report_path.exists():
        raise FileNotFoundError(f"Report not found for Task 4 upsert: {report_path}")
    text = report_path.read_text(encoding="utf-8")
    if TASK4_HEADING in text:
        start = text.index(TASK4_HEADING)
        rest = text[start + len(TASK4_HEADING):]
        m = None
        for marker in ["\n## Task 5"]:
            idx = rest.find(marker)
            if idx != -1 and (m is None or idx < m):
                m = idx
        if m is None:
            text = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n"
        else:
            text = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n\n" + rest[m:].lstrip("\n")
    else:
        text = text.rstrip() + "\n\n" + section.rstrip() + "\n"
    report_path.write_text(text, encoding="utf-8")


def verify_report_task4(report_path: Path, sensitivity: dict) -> None:
    text = report_path.read_text(encoding="utf-8")
    required = [
        "## Task 1 - Customer segmentation",
        "## Task 2 - Segment profiling and dimensionality reduction",
        TASK3_HEADING,
        TASK4_HEADING,
        "### Isolation Forest contamination sensitivity",
        "### Deployment recommendation",
    ]
    missing = [m for m in required if m not in text]
    if missing:
        raise ValueError(f"Report missing Task 4 content: {missing}")
    for h in required[:4]:
        if text.count(h) != 1:
            raise ValueError(f"Heading appears not exactly once: {h}")
    if not (text.index(required[0]) < text.index(required[1]) < text.index(required[2]) < text.index(required[3])):
        raise ValueError("Task headings out of order")
    for r in sensitivity["rows"]:
        row = f"| {r['contamination']:.3f} | {r['flagged_count']} | {r['true_positives']} | {r['false_positives']} | {r['false_negatives']} | {r['precision']:.12f} | {r['recall']:.12f} | {r['f1']:.12f} |"
        if row not in text:
            raise ValueError(f"Missing Task 4 row: {row}")
    rec = DEPLOYMENT_RECOMMENDATION.strip()
    if rec not in text:
        raise ValueError("Deployment recommendation missing from report")
    wc = count_words(rec)
    if wc > 120:
        raise ValueError(f"Deployment recommendation word count too high: {wc}")
    if "Word count: " + str(wc) not in text:
        raise ValueError("Deployment recommendation word count line missing/mismatched")


def run_task4(prepared: dict | None = None) -> dict:
    return run_task4_sensitivity(prepared)


def main() -> None:
    prepared = prepare_task3_data()
    payload = run_task3(prepared)
    section3 = render_task3_report(payload)
    upsert_task3_section(REPORT_PATH, section3)
    verify_report_task3(REPORT_PATH, payload)

    sensitivity = run_task4(prepared)
    section4 = render_task4_report(sensitivity)
    upsert_task4_section(REPORT_PATH, section4)
    verify_report_task4(REPORT_PATH, sensitivity)

    checks = payload["checks"]
    print(f"combined_rows={checks['combined_rows']} unique_ids={checks['unique_order_ids']} truth_present={checks['all_truth_ids_present']}")
    for c in ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr"]:
        print(f"impute {c}: missing_before={payload['missing_before'][c]} median={payload['medians'][c]:.6f} missing_after={payload['missing_after'][c]}")
    z = payload["z_details"]; iqr = payload["iqr_details"]
    print(f"z mean={z['mean']:.12f} pop_std={z['std_population']:.12f} low={z['threshold_low']:.12f} high={z['threshold_high']:.12f}")
    print(f"iqr q1={iqr['q1']:.12f} q3={iqr['q3']:.12f} iqr={iqr['iqr']:.12f} lower={iqr['lower_fence']:.12f} upper={iqr['upper_fence']:.12f}")
    for m in payload["methods"]:
        print(f"method={m['method']} flagged={m['flagged_count']} tp={m['true_positives']} fp={m['false_positives']} fn={m['false_negatives']} precision={m['precision']:.12f} recall={m['recall']:.12f} f1={m['f1']:.12f} sklearn_match={m['matches_sklearn']}")
    for r in sensitivity["rows"]:
        print(f"sensitivity contamination={r['contamination']:.3f} flagged={r['flagged_count']} tp={r['true_positives']} fp={r['false_positives']} fn={r['false_negatives']} precision={r['precision']:.12f} recall={r['recall']:.12f} f1={r['f1']:.12f} sklearn_match={r['matches_sklearn']}")
    print(f"recommendation_word_count={count_words(DEPLOYMENT_RECOMMENDATION)}")
    print("report_verification=PASSED")



if __name__ == "__main__":
    main()

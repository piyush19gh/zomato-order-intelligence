"""
Part B Stage 2 - Task 11: Logistic Regression (default vs class-weighted).

Uses frozen Part A split and leak-free Stage 1/Task 10 feature contract.
Both models are fitted on training data only and evaluated on the test set
as reporting figures (no model selection/tuning/threshold tuning).
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    make_feature_step,
    make_preprocessor,
    restaurant_frequency_counts,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"

TARGET = "cancelled"
POSITIVE = 1
NEGATIVE = 0
THRESHOLD = 0.5
PR_AUC_CONVENTION = "average_precision_score (sklearn AP; no interpolation)"


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    return train, test


def validate_split(train: pd.DataFrame, test: pd.DataFrame) -> None:
    assert len(train) == 9568
    assert len(test) == 2392
    for df in (train, test):
        assert TARGET in df.columns
        assert df[TARGET].isna().sum() == 0
        assert set(pd.unique(df[TARGET])).issubset({0, 1})
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))


def balanced_weights(y: pd.Series) -> dict:
    n = len(y)
    classes = [0, 1]
    counts = {c: int((y == c).sum()) for c in classes}
    weights = {c: n / (len(classes) * counts[c]) for c in classes}
    return {"n_samples": n, "n_classes": len(classes), "counts": counts, "weights": weights}


def make_logreg_pipeline(freq_counts: dict, class_weight=None) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", make_feature_step(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=True)),
            ("model", LogisticRegression(class_weight=class_weight)),
        ]
    )


def manual_metrics_from_cm(tn: int, fp: int, fn: int, tp: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def evaluate_model(name: str, pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= THRESHOLD).astype(int)
    y_true = y_test.astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    manual = manual_metrics_from_cm(int(tn), int(fp), int(fn), int(tp))
    lib_precision = float(precision_score(y_true, preds, pos_label=1, zero_division=0))
    lib_recall = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    lib_f1 = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
    checks = {
        "precision_match": abs(manual["precision"] - lib_precision) <= 1e-12,
        "recall_match": abs(manual["recall"] - lib_recall) <= 1e-12,
        "f1_match": abs(manual["f1"] - lib_f1) <= 1e-12,
    }
    assert all(checks.values()), (name, manual, lib_precision, lib_recall, lib_f1, checks)
    return {
        "name": name,
        "threshold": THRESHOLD,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": lib_precision,
        "recall": lib_recall,
        "f1": lib_f1,
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "manual_precision": manual["precision"],
        "manual_recall": manual["recall"],
        "manual_f1": manual["f1"],
        "manual_vs_sklearn_tolerance": 1e-12,
        "manual_checks": checks,
        "prob_min": float(np.min(probs)),
        "prob_max": float(np.max(probs)),
        "probs": probs,
        "preds": preds,
    }


def fit_and_evaluate(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    validate_split(train, test)
    freq_counts = restaurant_frequency_counts(train)
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].astype(int)
    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int)

    weights = balanced_weights(y_train)
    models = {}
    warnings_out = {}
    configs = {
        "default": dict(class_weight=None),
        "class_weight_balanced": dict(class_weight="balanced"),
    }
    for key, cfg in configs.items():
        pipe = make_logreg_pipeline(freq_counts=freq_counts, **cfg)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipe.fit(X_train, y_train)
        warnings_out[key] = [f"{w.category.__name__}: {w.message}" for w in caught]
        models[key] = pipe

    # sanity: no forbidden columns in transformed matrix
    for key, pipe in models.items():
        names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
        joined = " ".join(names)
        for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id", "is_value_outlier"]:
            assert bad not in joined, (key, bad)
        assert pipe.named_steps["features"].func.__name__ == "build_features"
        assert pipe.named_steps["features"].kw_args["freq_counts"] == freq_counts

    default_res = evaluate_model("LogisticRegression(default)", models["default"], X_test, y_test)
    weighted_res = evaluate_model("LogisticRegression(class_weight='balanced')", models["class_weight_balanced"], X_test, y_test)

    # five-order comparison (first 5 test rows in existing dataset order)
    sample = test.head(5).copy()
    sample_X = sample.drop(columns=[TARGET])
    sample_y = sample[TARGET].astype(int).to_numpy()
    d_probs = models["default"].predict_proba(sample_X)[:, 1]
    w_probs = models["class_weight_balanced"].predict_proba(sample_X)[:, 1]
    d_pred = (d_probs >= THRESHOLD).astype(int)
    w_pred = (w_probs >= THRESHOLD).astype(int)
    assert np.all(np.isfinite(d_probs)) and np.all(np.isfinite(w_probs))
    assert np.all((d_probs >= 0) & (d_probs <= 1))
    assert np.all((w_probs >= 0) & (w_probs <= 1))
    five_rows = []
    for i in range(len(sample)):
        five_rows.append({
            "order_id": int(sample.iloc[i]["order_id"]),
            "actual_cancelled": int(sample_y[i]),
            "default_p_cancelled": float(d_probs[i]),
            "default_pred": int(d_pred[i]),
            "weighted_p_cancelled": float(w_probs[i]),
            "weighted_pred": int(w_pred[i]),
        })

    return {
        "freq_counts_len": len(freq_counts),
        "weights": weights,
        "warnings": warnings_out,
        "default": default_res,
        "weighted": weighted_res,
        "five_rows": five_rows,
        "models": models,
    }


def _fmt(x: float) -> str:
    return f"{x:.6f}"


def render_task11_section(result: dict) -> str:
    d = result["default"]
    w = result["weighted"]
    wt = result["weights"]
    w0 = wt["weights"][0]
    w1 = wt["weights"][1]
    lines = []
    lines.append("## Task 11 - Logistic regression (leak-free)")
    lines.append("")
    lines.append("### Model configurations")
    lines.append("")
    lines.append("Two leak-free logistic-regression pipelines were fitted independently on the full training set (no test-set model selection/tuning):")
    lines.append("")
    lines.append("| Model | Estimator configuration |")
    lines.append("| --- | --- |")
    lines.append("| A. Default logistic regression | `LogisticRegression()` (all other settings default) |")
    lines.append("| B. Class-weighted logistic regression | `LogisticRegression(class_weight='balanced')` (all other settings default) |")
    lines.append("")
    lines.append("### Leak-free pipeline / protocol")
    lines.append("")
    lines.append("- Frozen Part A split used as-is (`data/train.csv` 9568 rows, `data/test.csv` 2392 rows). No regeneration/resplit/imputation of source files.")
    lines.append("- First step: `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` with `freq_counts` computed from training data only (`restaurant_id.value_counts().to_dict()`; unseen IDs map to 0).")
    lines.append("- Preprocessing (existing `src/features.py` design, fit on training only): median numeric imputation + `StandardScaler`; most-frequent categorical imputation + `OneHotEncoder(drop='first', handle_unknown='ignore')`.")
    lines.append("- Permitted features only (20): numeric `" + "`, `".join(NUMERIC_FEATURES) + "`; categorical `" + "`, `".join(CATEGORICAL_FEATURES) + "`. Forbidden/leaky columns (`refund_issued`, `delivery_time_min`, `cancelled` target, raw IDs/timestamps/audit flags) excluded from transformed matrices.")
    lines.append("- Threshold for reported class predictions/confusion matrices: default `0.5`. Probability metrics (PR-AUC/ROC-AUC) use positive-class probabilities, not thresholded labels.")
    lines.append("- Test-set metrics are reporting-only diagnostics for this task; final model selection belongs to Task 12 (training-only CV).")
    lines.append("")
    lines.append("### Balanced class weights (from training data)")
    lines.append("")
    lines.append("Formula: `weight_c = n_samples / (n_classes * n_c)`")
    lines.append("")
    lines.append(f"- `n_samples={wt['n_samples']}`, `n_classes={wt['n_classes']}`")
    lines.append(f"- Class 0 (not cancelled): count={wt['counts'][0]}, weight={w0:.6f}")
    lines.append(f"- Class 1 (cancelled): count={wt['counts'][1]}, weight={w1:.6f}")
    lines.append(f"- Positive/negative weight ratio: { (w1/w0):.6f} (cancelled orders are weighted { (w1/w0):.2f}x more than non-cancelled orders).")
    lines.append("")
    lines.append("### Test-set metrics (reporting only; threshold=0.5)")
    lines.append("")
    lines.append("| Model | TN | FP | FN | TP | Precision (pos) | Recall (pos) | F1 (pos) | Accuracy | PR-AUC (AP) | ROC-AUC |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in [d, w]:
        lines.append(f"| {r['name']} | {r['tn']} | {r['fp']} | {r['fn']} | {r['tp']} | {_fmt(r['precision'])} | {_fmt(r['recall'])} | {_fmt(r['f1'])} | {_fmt(r['accuracy'])} | {_fmt(r['pr_auc'])} | {_fmt(r['roc_auc'])} |")
    lines.append("")
    lines.append("Confusion matrices (rows=actual, cols=predicted; labels [0,1]):")
    lines.append("")
    for r in [d, w]:
        lines.append(f"**{r['name']}**")
        lines.append("")
        lines.append("|  | Pred 0 | Pred 1 |")
        lines.append("| --- | ---: | ---: |")
        lines.append(f"| Actual 0 | TN={r['tn']} | FP={r['fp']} |")
        lines.append(f"| Actual 1 | FN={r['fn']} | TP={r['tp']} |")
        lines.append("")
    lines.append("### Manual metric verification (from confusion-matrix cells)")
    lines.append("")
    lines.append("Manual formulas (zero-denominator => 0, consistent with `zero_division=0`): `precision=TP/(TP+FP)`, `recall=TP/(TP+FN)`, `F1=2*precision*recall/(precision+recall)`.")
    lines.append("")
    lines.append("| Model | Manual precision | sklearn precision | Manual recall | sklearn recall | Manual F1 | sklearn F1 | |manual-sklearn| <= 1e-12 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in [d, w]:
        ok = all(r["manual_checks"].values())
        lines.append(f"| {r['name']} | {_fmt(r['manual_precision'])} | {_fmt(r['precision'])} | {_fmt(r['manual_recall'])} | {_fmt(r['recall'])} | {_fmt(r['manual_f1'])} | {_fmt(r['f1'])} | {'PASS' if ok else 'FAIL'} |")
    lines.append("")
    lines.append("Printed assertion result (both models): PASS (precision/recall/F1 manual values match sklearn within abs tolerance 1e-12).")
    lines.append("")
    lines.append("### Five-order probability/class comparison (first 5 test rows, same rows for both models)")
    lines.append("")
    lines.append("| order_id | Actual cancelled | Default P(cancelled=1) | Default pred (thr=0.5) | Weighted P(cancelled=1) | Weighted pred (thr=0.5) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in result["five_rows"]:
        lines.append(f"| {row['order_id']} | {row['actual_cancelled']} | {row['default_p_cancelled']:.6f} | {row['default_pred']} | {row['weighted_p_cancelled']:.6f} | {row['weighted_pred']} |")
    lines.append("")
    lines.append(
        "Probability vs class prediction: the model outputs `P(cancelled=1)` (a score between 0 and 1). "
        "A binary class prediction applies a decision threshold (here 0.5): predict cancelled when probability >= 0.5, else not cancelled. "
        "The same probability can produce different class decisions under different thresholds; class weighting changes the fitted model and therefore its probabilities, not just the threshold."
    )
    lines.append("")
    lines.append("### Interpretation (observed test results; reporting only)")
    lines.append("")
    # dynamic but honest interpretation
    if w["recall"] > d["recall"]:
        recall_text = f"Class weighting improves positive-class recall ({_fmt(d['recall'])} -> {_fmt(w['recall'])}), meaning more actual cancellations are flagged."
    elif w["recall"] < d["recall"]:
        recall_text = f"Class weighting reduces positive-class recall ({_fmt(d['recall'])} -> {_fmt(w['recall'])}) on this test set."
    else:
        recall_text = f"Class weighting leaves positive-class recall unchanged ({_fmt(d['recall'])} -> {_fmt(w['recall'])}) on this test set."
    if w["precision"] < d["precision"]:
        prec_text = f"Precision decreases ({_fmt(d['precision'])} -> {_fmt(w['precision'])}) and false positives increase ({d['fp']} -> {w['fp']}), the expected trade-off when the model is pushed to flag more positives."
    elif w["precision"] > d["precision"]:
        prec_text = f"Precision increases ({_fmt(d['precision'])} -> {_fmt(w['precision'])}) while false positives change ({d['fp']} -> {w['fp']})."
    else:
        prec_text = f"Precision is unchanged ({_fmt(d['precision'])} -> {_fmt(w['precision'])}) and false positives are {d['fp']} -> {w['fp']}."
    lines.append(f"- {recall_text}")
    lines.append(f"- {prec_text}")
    lines.append(f"- F1 changes from {_fmt(d['f1'])} to {_fmt(w['f1'])}; PR-AUC (threshold-free) is {_fmt(d['pr_auc'])} (default) vs {_fmt(w['pr_auc'])} (weighted), ROC-AUC {_fmt(d['roc_auc'])} vs {_fmt(w['roc_auc'])}.")
    if d["tp"] == 0 and d["fp"] == 0:
        lines.append("- The default model predicts no positive cases at threshold 0.5 (TP=FP=0), so it behaves like a never-cancelled classifier on this threshold despite non-zero probabilities; this yields high accuracy but zero recall/F1 for cancellations and is operationally useless for proactive intervention.")
    lines.append("- These test metrics must not determine final model selection. Task 12 will compare candidates using training-only stratified cross-validation and the pre-registered PR-AUC criterion; the test set remains for later reporting.")
    lines.append("- Probabilities are model scores, not calibrated real-world cancellation probabilities (no calibration evidence).")
    conv = result["warnings"]
    if conv["default"] or conv["class_weight_balanced"]:
        lines.append(f"- Convergence warnings observed (default={len(conv['default'])}, weighted={len(conv['class_weight_balanced'])}); reported here, no default estimator settings changed.")
    else:
        lines.append("- Convergence warnings: none observed.")
    lines.append("")
    lines.append("### Reproducibility (Task 11)")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_cancel_logistic.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_cancel_logistic.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def _replace_task_section(text: str, marker: str, section: str) -> str:
    """Replace one level-two task section while preserving later sections."""
    start = text.index(marker)
    remainder = text[start + len(marker):]
    next_section = remainder.find("\n## ")
    if next_section == -1:
        return text[:start].rstrip() + "\n\n" + section.rstrip() + "\n"
    tail = remainder[next_section:].lstrip("\n")
    return text[:start].rstrip() + "\n\n" + section.rstrip() + "\n\n" + tail.rstrip() + "\n"


def upsert_task11_report(report_path: Path, result: dict) -> None:
    marker = "## Task 11 - Logistic regression (leak-free)"
    section = render_task11_section(result)
    text = report_path.read_text(encoding="utf-8") if report_path.exists() else "# Part B Stage 2 - Cancellation-risk classifier\n"
    if marker in text:
        text = _replace_task_section(text, marker, section)
    else:
        text = text.rstrip() + "\n\n" + section
    report_path.write_text(text, encoding="utf-8")


def verify_report(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    required = [
        "## Task 11 - Logistic regression (leak-free)",
        "LogisticRegression()",
        "class_weight='balanced'",
        "FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})",
        "Manual metric verification",
        "Five-order probability/class comparison",
        "PASS (precision/recall/F1 manual values match sklearn",
        "PR-AUC (AP)",
        "Task 12 will compare candidates using training-only stratified cross-validation",
    ]
    missing = [m for m in required if m not in text]
    assert not missing, missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-write-report", action="store_true")
    args = parser.parse_args()
    train, test = load_split()
    result = fit_and_evaluate(train, test)

    print("=== Part B Stage 2 Task 11: logistic regression ===")
    for k in ["default", "weighted"]:
        r = result[k]
        print(f"[{r['name']}]")
        print(f"  tn_fp_fn_tp={r['tn']},{r['fp']},{r['fn']},{r['tp']}")
        print(f"  precision={r['precision']:.12f} recall={r['recall']:.12f} f1={r['f1']:.12f}")
        print(f"  accuracy={r['accuracy']:.12f} pr_auc={r['pr_auc']:.12f} roc_auc={r['roc_auc']:.12f}")
        print(f"  manual_precision={r['manual_precision']:.12f} manual_recall={r['manual_recall']:.12f} manual_f1={r['manual_f1']:.12f}")
        print(f"  manual_matches_sklearn={all(r['manual_checks'].values())}")
    w = result["weights"]
    print(f"class_weights n={w['n_samples']} n_classes={w['n_classes']} neg_count={w['counts'][0]} pos_count={w['counts'][1]} w0={w['weights'][0]:.12f} w1={w['weights'][1]:.12f}")
    print("five_order_comparison:")
    for row in result["five_rows"]:
        print(row)
    print(f"convergence_warnings_default={len(result['warnings']['default'])} weighted={len(result['warnings']['class_weight_balanced'])}")
    if not args.no_write_report:
        upsert_task11_report(args.report_path, result)
        verify_report(args.report_path)
        print(f"report_updated={args.report_path}")
        print("report_verification=PASSED")


if __name__ == "__main__":
    main()

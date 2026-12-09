"""
Part B Stage 2 - Task 9: framing and imbalance diagnostics.

Uses the frozen Part A split (data/train.csv, data/test.csv) read-only.
Fits a never-cancelled DummyClassifier on training data only and reports
test-set diagnostics. All outputs are reporting-only (no model selection).

PR-AUC convention (used throughout Stage 2): average_precision_score from
scikit-learn (area under the precision-recall curve computed from
precision/recall at score thresholds; no interpolation). The no-skill
baseline PR-AUC equals the observed positive-class prevalence.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    recall_score,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"

TARGET = "cancelled"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
PR_AUC_CONVENTION = "average_precision_score (sklearn AP; no interpolation)"
EXPECTED_TRAIN_ROWS = 9568
EXPECTED_TEST_ROWS = 2392


def load_split(train_path: Path = TRAIN_PATH, test_path: Path = TEST_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test


def validate_split(train: pd.DataFrame, test: pd.DataFrame) -> None:
    assert len(train) == EXPECTED_TRAIN_ROWS, (len(train), EXPECTED_TRAIN_ROWS)
    assert len(test) == EXPECTED_TEST_ROWS, (len(test), EXPECTED_TEST_ROWS)
    for name, df in [("train", train), ("test", test)]:
        assert TARGET in df.columns, name
        assert df[TARGET].isna().sum() == 0, f"{name} has missing target"
        vals = set(pd.unique(df[TARGET]))
        assert vals.issubset({0, 1}), (name, vals)
    overlap = set(train["order_id"]).intersection(set(test["order_id"]))
    assert not overlap, f"train/test order_id overlap: {len(overlap)}"


def class_counts(df: pd.DataFrame) -> dict:
    total = len(df)
    neg = int((df[TARGET] == NEGATIVE_LABEL).sum())
    pos = int((df[TARGET] == POSITIVE_LABEL).sum())
    assert neg + pos == total
    return {
        "rows": total,
        "negative_count": neg,
        "positive_count": pos,
        "negative_pct": neg / total * 100.0,
        "positive_pct": pos / total * 100.0,
        "positive_rate": pos / total,
    }


def run_dummy_baseline(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    X_train = train[[TARGET]].copy()  # DummyClassifier ignores X but needs shape
    y_train = train[TARGET].astype(int)
    X_test = test[[TARGET]].copy()
    y_test = test[TARGET].astype(int)

    clf = DummyClassifier(strategy="constant", constant=NEGATIVE_LABEL)
    clf.fit(X_train, y_train)

    # Constant class predictions (all 0) for confusion/accuracy/recall.
    y_pred = clf.predict(X_test)
    # Constant positive-class score for PR-AUC evaluation (probability of class 1 = 0.0 for every row).
    y_score = np.full(len(y_test), 0.0, dtype=float)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    acc = accuracy_score(y_test, y_pred)
    recall_pos = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    pr_auc_no_skill = average_precision_score(y_test, y_score)

    # Assertions / identity checks required by Task 9.
    assert set(np.unique(y_pred)).issubset({0})
    assert int(fp) == 0
    assert int(tp) == 0
    assert int(tn) == int((y_test == 0).sum())
    assert int(fn) == int((y_test == 1).sum())
    test_pos_rate = float((y_test == 1).mean())
    assert np.isclose(acc, 1.0 - test_pos_rate)
    assert np.isclose(pr_auc_no_skill, test_pos_rate)
    # Explicit verification: constant positive scores produce AP == positive prevalence.
    assert np.isclose(average_precision_score(y_test, np.zeros(len(y_test))), test_pos_rate)

    return {
        "accuracy": float(acc),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "positive_recall": float(recall_pos),
        "no_skill_pr_auc": float(pr_auc_no_skill),
        "test_positive_rate": test_pos_rate,
        "n_test": int(len(y_test)),
    }


def build_report(train_stats: dict, test_stats: dict, dummy: dict) -> str:
    lines = []
    lines.append("# Part B Stage 2 - Cancellation-risk classifier")
    lines.append("")
    lines.append("## Task 9 - Framing and imbalance diagnostics")
    lines.append("")
    lines.append("### Stage 2 objective")
    lines.append("")
    lines.append(
        "Predict whether an order will be cancelled at order time so operations can "
        "proactively confirm risky orders before a rider is dispatched. This stage "
        "uses the frozen Part A split (`data/train.csv`, `data/test.csv`) and treats "
        "Task 9 outputs as reporting-only diagnostics (no model selection/tuning)."
    )
    lines.append("")
    lines.append("### Problem framing")
    lines.append("")
    lines.append("| Item | Definition |")
    lines.append("| --- | --- |")
    lines.append(f"| Target | `{TARGET}` (binary) |")
    lines.append(f"| Positive class | `cancelled = {POSITIVE_LABEL}` (order cancelled) |")
    lines.append(f"| Negative class | `cancelled = {NEGATIVE_LABEL}` (order not cancelled) |")
    lines.append("| Prediction point | Order time (pre-dispatch / pre-delivery) |")
    lines.append("| False negative business cost | INR 120 (missed cancellation; wasted rider dispatch) |")
    lines.append("| False positive business cost | INR 15 (unnecessary proactive confirmation call) |")
    lines.append("| Primary model-selection metric (later Stage 2 tasks) | Precision-recall AUC (PR-AUC) |")
    lines.append(f"| PR-AUC reporting convention | `{PR_AUC_CONVENTION}` |")
    lines.append("")
    lines.append(
        "PR-AUC convention note: `average_precision_score(y_true, y_score)` is used "
        "consistently for probability/score-based PR-AUC reporting. For a no-skill "
        "classifier with constant positive-class scores, this equals the observed "
        "positive-class prevalence in the evaluated set."
    )
    lines.append("")
    lines.append("### Dataset verification (frozen Part A split)")
    lines.append("")
    lines.append(
        "Verified on the existing split files (not regenerated/resplit/modified): "
        f"train rows={train_stats['rows']}, test rows={test_stats['rows']}; "
        "target values are only 0/1; no missing target values; no train/test `order_id` overlap."
    )
    lines.append("")
    lines.append("### Class distribution (actual calculated values)")
    lines.append("")
    lines.append("| Split | Rows | Negative (0) | Positive (1) | Negative % | Positive % |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, stats in [("Train", train_stats), ("Test", test_stats)]:
        lines.append(
            f"| {name} | {stats['rows']} | {stats['negative_count']} | {stats['positive_count']} | "
            f"{stats['negative_pct']:.4f}% | {stats['positive_pct']:.4f}% |"
        )
    lines.append("")
    lines.append(
        "The class distribution is imbalanced (about 6.54% cancelled in both splits), "
        "consistent with the frozen stratified Part A split."
    )
    lines.append("")
    lines.append("### Dummy baseline (never-cancelled)")
    lines.append("")
    lines.append(
        "A `DummyClassifier(strategy='constant', constant=0)` was fit on training data only "
        "and evaluated on the frozen test set. Class predictions are constant 0; PR-AUC is "
        "evaluated using constant positive-class scores (0.0 for every test row) under the "
        "stated `average_precision_score` convention."
    )
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | ---: |")
    lines.append(f"| Test accuracy (never-cancelled dummy) | {dummy['accuracy']:.6f} ({dummy['accuracy']*100:.4f}%) |")
    lines.append(f"| Test positive-class recall | {dummy['positive_recall']:.6f} |")
    lines.append(f"| No-skill PR-AUC (AP, constant positive scores) | {dummy['no_skill_pr_auc']:.6f} |")
    lines.append(f"| Test positive prevalence (reference) | {dummy['test_positive_rate']:.6f} |")
    lines.append("")
    lines.append("Dummy confusion matrix (test set, rows=actual, cols=predicted; labels [0,1]):")
    lines.append("")
    lines.append("|  | Pred 0 (not cancelled) | Pred 1 (cancelled) |")
    lines.append("| --- | ---: | ---: |")
    lines.append(f"| Actual 0 (not cancelled) | TN = {dummy['tn']} | FP = {dummy['fp']} |")
    lines.append(f"| Actual 1 (cancelled) | FN = {dummy['fn']} | TP = {dummy['tp']} |")
    lines.append("")
    lines.append(
        "The never-cancelled dummy is accurate because most orders are not cancelled, but it "
        "detects zero cancelled orders (positive-class recall 0.0), so it is useless for the "
        "business objective."
    )
    lines.append("")
    lines.append("### Metric interpretation (Task 9)")
    lines.append("")
    lines.append(
        "Accuracy is a poor headline metric here because a never-cancelled classifier achieves "
        f"{dummy['accuracy']*100:.2f}% accuracy by predicting the majority class while missing every "
        "cancellation (recall 0.0), which is the costly failure mode. ROC-AUC can also be a weak "
        "primary business metric for rare-event prioritization because it summarizes ranking over both "
        "classes and can look optimistic when negatives dominate; PR-AUC is preferred because it focuses "
        "on precision-recall tradeoffs for the positive (cancelled) class that operations must act on."
    )
    lines.append("")
    lines.append(
        "The no-skill PR-AUC baseline is "
        f"{dummy['no_skill_pr_auc']:.6f} (equal to the test positive rate), so later models must beat this "
        "positive-class precision-recall baseline while being evaluated under the same frozen split and "
        "PR-AUC convention."
    )
    lines.append("")
    lines.append("### Reproducibility")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_cancel_baseline.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_cancel_baseline.py")
    lines.append("```")
    lines.append("")
    lines.append(
        "Outputs above are diagnostics/reporting only. No test-set model selection was performed."
    )
    lines.append("")
    return "\n".join(lines)


def required_report_markers(train_stats: dict, test_stats: dict, dummy: dict) -> list[str]:
    return [
        "# Part B Stage 2 - Cancellation-risk classifier",
        "## Task 9 - Framing and imbalance diagnostics",
        "cancelled = 1",
        "cancelled = 0",
        "INR 120",
        "INR 15",
        "Primary model-selection metric (later Stage 2 tasks) | Precision-recall AUC (PR-AUC)",
        PR_AUC_CONVENTION,
        f"| Train | {train_stats['rows']} | {train_stats['negative_count']} | {train_stats['positive_count']} |",
        f"| Test | {test_stats['rows']} | {test_stats['negative_count']} | {test_stats['positive_count']} |",
        f"Test accuracy (never-cancelled dummy) | {dummy['accuracy']:.6f}",
        f"No-skill PR-AUC (AP, constant positive scores) | {dummy['no_skill_pr_auc']:.6f}",
        f"TN = {dummy['tn']}",
        f"FN = {dummy['fn']}",
        "positive-class recall 0.0",
    ]


def verify_report(path: Path, markers: list[str]) -> None:
    text = path.read_text(encoding="utf-8")
    missing = [m for m in markers if m not in text]
    assert not missing, f"Report missing required content: {missing}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-write-report", action="store_true")
    args = parser.parse_args()

    train, test = load_split()
    validate_split(train, test)
    train_stats = class_counts(train)
    test_stats = class_counts(test)
    dummy = run_dummy_baseline(train, test)

    print("=== Part B Stage 2 Task 9: cancellation framing/baseline ===")
    print(f"train_rows={train_stats['rows']} test_rows={test_stats['rows']}")
    print(f"train_target_values={sorted(train[TARGET].unique().tolist())} test_target_values={sorted(test[TARGET].unique().tolist())}")
    print(f"train_missing_target={int(train[TARGET].isna().sum())} test_missing_target={int(test[TARGET].isna().sum())}")
    print(f"train_test_order_id_overlap={len(set(train['order_id']).intersection(set(test['order_id'])))}")
    print("class_counts:")
    for name, stats in [("train", train_stats), ("test", test_stats)]:
        print(
            f"  {name}: rows={stats['rows']} neg={stats['negative_count']} pos={stats['positive_count']} "
            f"neg_pct={stats['negative_pct']:.6f} pos_pct={stats['positive_pct']:.6f}"
        )
    print("dummy_baseline:")
    print(f"  accuracy={dummy['accuracy']:.12f}")
    print(f"  confusion_matrix_tn_fp_fn_tp={dummy['tn']},{dummy['fp']},{dummy['fn']},{dummy['tp']}")
    print(f"  positive_recall={dummy['positive_recall']:.12f}")
    print(f"  no_skill_pr_auc_average_precision={dummy['no_skill_pr_auc']:.12f}")
    print(f"  test_positive_prevalence={dummy['test_positive_rate']:.12f}")
    print(f"pr_auc_convention={PR_AUC_CONVENTION}")
    print("assertions: PASSED")

    if not args.no_write_report:
        report = build_report(train_stats, test_stats, dummy)
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        args.report_path.write_text(report, encoding="utf-8")
        verify_report(args.report_path, required_report_markers(train_stats, test_stats, dummy))
        print(f"report_written={args.report_path}")
        print("report_verification=PASSED")


if __name__ == "__main__":
    main()

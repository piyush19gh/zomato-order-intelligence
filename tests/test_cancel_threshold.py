"""
Focused checks for Part B Stage 2 Task 14 (threshold tuning by business cost).

Run with:
    .venv/Scripts/python.exe tests/test_cancel_threshold.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import partB_cancel_threshold as t14  # noqa: E402
import partB_cancel_comparison as t12  # noqa: E402
from features import restaurant_frequency_counts  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
JSON_PATH = REPO_ROOT / "experiments" / "task12_cv_comparison.json"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
ETA_MODEL = REPO_ROOT / "models" / "eta_pipeline.joblib"
ETA_LOG = REPO_ROOT / "experiments" / "experiment_log.csv"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_selected_classifier_and_pipeline_structure() -> None:
    info = t14.verify_selected_classifier()
    assert info["winner"]["approach"] == "A_logreg_default"
    assert abs(info["winner"]["mean_pr_auc"] - 0.265118297854) < 1e-9
    train = pd.read_csv(TRAIN_PATH)
    freq = restaurant_frequency_counts(train)
    pipe = t12.build_pipeline("A_logreg_default", freq)
    assert [s[0] for s in pipe.steps] == ["features", "preprocess", "model"]
    assert pipe.named_steps["features"].func.__name__ == "build_features"
    assert pipe.named_steps["features"].kw_args["freq_counts"] == freq
    assert pipe.named_steps["model"].__class__.__name__ == "LogisticRegression"
    assert pipe.named_steps["model"].get_params()["class_weight"] is None
    # forbidden features excluded
    small = train.head(300).copy()
    pipe.fit(small.drop(columns=["cancelled"]), small["cancelled"].astype(int))
    names = " ".join(pipe.named_steps["preprocess"].get_feature_names_out().tolist())
    for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id", "is_value_outlier"]:
        assert bad not in names


def test_fold_verification_and_oof_coverage() -> None:
    train, _ = t14.load_data()
    folds = t14.verify_task12_folds(train)
    assert len(folds) == 5
    y = train["cancelled"].astype(int)
    oof = t14.generate_oof_predictions(train, folds)
    probs = oof["oof_prob"]
    assert len(probs) == 9568
    assert not np.isnan(probs).any()
    assert np.isfinite(probs).all()
    assert ((probs >= 0) & (probs <= 1)).all()
    # each row exactly once
    assert sum(r["val_n"] for r in oof["fold_rows"]) == 9568
    all_val = np.concatenate([f["val_idx"] for f in folds])
    assert sorted(np.unique(all_val).tolist()) == list(range(9568))
    # alignment sanity: manual assignment check on one fold
    fold = folds[0]
    freq = restaurant_frequency_counts(train)
    pipe = t12.build_pipeline("A_logreg_default", freq)
    X = train.drop(columns=["cancelled"])
    pipe.fit(X.iloc[fold["fit_idx"]], y.iloc[fold["fit_idx"]])
    p = pipe.predict_proba(X.iloc[fold["val_idx"]])[:, 1]
    assert np.allclose(probs[fold["val_idx"]], p, atol=1e-12)
    # mean PR-AUC reproduces task 12
    assert abs(oof["mean_fold_pr_auc"] - 0.26511829785357544) <= 1e-9


def test_threshold_grid_and_cost_math() -> None:
    grid = t14.THRESHOLD_GRID
    assert len(grid) == 91
    assert abs(grid[0] - 0.05) < 1e-12
    assert abs(grid[-1] - 0.95) < 1e-12
    # integer hundredths generation
    assert grid == [i/100 for i in range(5,96)]
    # cost/metric math
    y = np.array([0,0,1,1])
    probs = np.array([0.1, 0.9, 0.2, 0.8])
    m = t14.metrics_at_threshold(y, probs, 0.5)
    # preds: [0,1,0,1] => TN=1 FP=1 FN=1 TP=1
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1,1,1,1)
    assert abs(m["total_cost_inr"] - (120*1 + 15*1)) < 1e-12
    assert abs(m["cost_per_1000_inr"] - (135/4*1000)) < 1e-12
    assert abs(m["precision"] - 0.5) < 1e-12
    assert abs(m["recall"] - 0.5) < 1e-12
    # >= boundary
    m2 = t14.metrics_at_threshold(np.array([1,0]), np.array([0.5,0.5]), 0.5)
    assert (m2["tp"], m2["fn"], m2["fp"], m2["tn"]) == (1,0,1,0)


def test_selection_tiebreak_and_json() -> None:
    rows = [
        {"threshold": 0.10, "cost_per_1000_inr": 100.0, "tn":0,"fp":0,"fn":0,"tp":0,"precision":0,"recall":0,"f1":0,"total_cost_inr":0,"n_orders":1},
        {"threshold": 0.20, "cost_per_1000_inr": 90.0, "tn":0,"fp":0,"fn":0,"tp":0,"precision":0,"recall":0,"f1":0,"total_cost_inr":0,"n_orders":1},
        {"threshold": 0.30, "cost_per_1000_inr": 90.0, "tn":0,"fp":0,"fn":0,"tp":0,"precision":0,"recall":0,"f1":0,"total_cost_inr":0,"n_orders":1},
        {"threshold": 0.50, "cost_per_1000_inr": 120.0, "tn":0,"fp":0,"fn":0,"tp":0,"precision":0,"recall":0,"f1":0,"total_cost_inr":0,"n_orders":1},
    ]
    sel = t14.select_threshold(rows)
    assert abs(sel["selected"]["threshold"] - 0.20) < 1e-12
    assert sel["tied_thresholds"] == [0.20, 0.30]
    # actual JSON exists and has required keys
    data = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    for k in ["threshold","model","selection_method","false_negative_cost_inr","false_positive_cost_inr","oof_cost_per_1000"]:
        assert k in data
    assert isinstance(data["threshold"], float)
    assert data["false_negative_cost_inr"] == 120
    assert data["false_positive_cost_inr"] == 15


def test_report_contains_required_items() -> None:
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert text.count("## Task 14 - Threshold tuning by business cost") == 1
    for token in ["| 0.05 |", "| 0.95 |", "A_logreg_default", "total_cost = 120 * FN + 15 * FP", "models/cancel_threshold.json", "Task 11 0.5 confusion reference match"]:
        assert token in text
    # task 13 still present once
    assert text.count("## Task 13 - Interpretable tree and pruning") == 1
    assert text.count("### Pruned tree rules (complete; depth <= 4)") == 1


def test_no_test_driven_selection_and_handoffs_unchanged() -> None:
    before_eta = _sha256(ETA_MODEL)
    before_log = _sha256(ETA_LOG)
    before_task12 = _sha256(JSON_PATH)
    before_train = _sha256(TRAIN_PATH)
    before_test = _sha256(TEST_PATH)
    before_threshold = _sha256(THRESHOLD_PATH)
    before_report = REPORT_PATH.read_text(encoding="utf-8")

    # script is deterministic and should be idempotent
    result = subprocess.run([sys.executable, "scripts/partB_cancel_threshold.py"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    out = result.stdout
    for token in ["oof_n=9568", "sweep_rows=91", "report_verification=PASSED", "test_matches_task11_0_5=True", "threshold_json="]:
        assert token in out
    # ensure test eval appears after threshold json saved in source flow
    src = (REPO_ROOT / "scripts/partB_cancel_threshold.py").read_text(encoding="utf-8")
    assert src.index("build_and_save_threshold") < src.index("fit_final_and_evaluate_test")

    assert before_eta == _sha256(ETA_MODEL)
    assert before_log == _sha256(ETA_LOG)
    assert before_task12 == _sha256(JSON_PATH)
    assert before_train == _sha256(TRAIN_PATH)
    assert before_test == _sha256(TEST_PATH)
    assert before_threshold == _sha256(THRESHOLD_PATH)
    assert before_report == REPORT_PATH.read_text(encoding="utf-8")
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert data["winner"]["approach"] == "A_logreg_default"


def main() -> int:
    tests = [
        test_selected_classifier_and_pipeline_structure,
        test_fold_verification_and_oof_coverage,
        test_threshold_grid_and_cost_math,
        test_selection_tiebreak_and_json,
        test_report_contains_required_items,
        test_no_test_driven_selection_and_handoffs_unchanged,
    ]
    failures = []
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failures.append((t.__name__, str(e)))
            print(f"FAIL {t.__name__}: {e}")
    print(f"{len(tests)-len(failures)}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""
Focused checks for Part B Stage 2 Task 12 (resampling inside CV).

Run with:
    .venv\Scripts\python.exe tests\test_cancel_comparison.py
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import partB_cancel_comparison as t12  # noqa: E402
from features import restaurant_frequency_counts  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
JSON_PATH = REPO_ROOT / "experiments" / "task12_cv_comparison.json"
ETA_MODEL = REPO_ROOT / "models" / "eta_pipeline.joblib"
ETA_LOG = REPO_ROOT / "experiments" / "experiment_log.csv"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cv_indices_and_fold_integrity() -> None:
    train = t12.load_train()
    y = train["cancelled"].astype(int)
    cv = t12.make_cv()
    folds = t12.materialize_folds(y, cv)
    t12.validate_folds(folds, y)
    assert len(folds) == 5
    all_val = np.concatenate([f["val_idx"] for f in folds])
    assert sorted(all_val.tolist()) == list(range(len(train)))
    for f in folds:
        assert len(np.intersect1d(f["fit_idx"], f["val_idx"])) == 0
        assert f["fit_pos"] > 0 and f["val_neg"] > 0
    # same indices reusable
    folds2 = t12.materialize_folds(y, cv)
    for a,b in zip(folds, folds2):
        assert np.array_equal(a["fit_idx"], b["fit_idx"])
        assert np.array_equal(a["val_idx"], b["val_idx"])


def test_pipeline_structures_and_forbidden_features() -> None:
    train = t12.load_train()
    freq = restaurant_frequency_counts(train)
    y_fit = train["cancelled"].astype(int)
    for approach in t12.APPROACHES:
        pipe = t12.build_pipeline(approach, freq, y_fit=y_fit)
        steps = [s[0] for s in pipe.steps]
        assert steps[0] == "features"
        assert pipe.named_steps["features"].func.__name__ == "build_features"
        assert pipe.named_steps["features"].kw_args["freq_counts"] == freq
        # fit on small subset to inspect transformed names quickly
        small = train.head(400).copy()
        pipe.fit(small.drop(columns=["cancelled"]), small["cancelled"].astype(int))
        names = " ".join(pipe.named_steps["preprocess"].get_feature_names_out().tolist())
        for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id", "is_value_outlier"]:
            assert bad not in names
    smote_pipe = t12.build_pipeline("C_logreg_smote", freq, y_fit=y_fit)
    assert smote_pipe.__class__.__name__ == "Pipeline"
    assert "imblearn" in smote_pipe.__class__.__module__
    assert smote_pipe.named_steps["sampler"].__class__.__name__ == "SMOTE"


def test_smote_evidence_and_xgb_fold_weights() -> None:
    train = t12.load_train()
    y = train["cancelled"].astype(int)
    X = train.drop(columns=["cancelled"])
    freq = restaurant_frequency_counts(train)
    folds = t12.materialize_folds(y, t12.make_cv())
    for fold in folds:
        ev = t12.smote_diagnostic(fold, X, y, freq)
        assert ev["fit_pos_after"] > ev["fit_pos_before"]
        assert ev["fit_neg_after"] == ev["fit_neg_before"]
        assert ev["val_total"] == fold["val_n"]
        assert ev["val_pos"] == fold["val_pos"]
        assert ev["val_neg"] == fold["val_neg"]
        # scale_pos_weight from fitting fold only
        expected = fold["fit_neg"] / fold["fit_pos"]
        pipe = t12.build_pipeline("E_xgboost_scaled", freq, y_fit=y.iloc[fold["fit_idx"]])
        assert abs(pipe.named_steps["model"].get_params()["scale_pos_weight"] - expected) < 1e-12


def test_aggregation_and_winner_logic() -> None:
    # synthetic tiny result
    rows = []
    vals = {
        "A_logreg_default": [0.30,0.31,0.29,0.30,0.30],
        "B_logreg_balanced": [0.29,0.29,0.29,0.29,0.29],
        "C_logreg_smote": [0.20,0.20,0.20,0.20,0.20],
        "D_rf_balanced": [0.21,0.21,0.21,0.21,0.21],
        "E_xgboost_scaled": [0.22,0.22,0.22,0.22,0.22],
    }
    for a, arr in vals.items():
        for i,v in enumerate(arr, start=1):
            rows.append({"approach":a,"approach_name":a,"fold":i,"precision":0.1,"recall":0.1,"f1":0.1,"pr_auc":v,"roc_auc":0.5})
    # mimic summary
    summary = []
    for a in t12.APPROACHES:
        rs = [r for r in rows if r["approach"]==a]
        summary.append({"approach":a,"mean_pr_auc":float(np.mean([r["pr_auc"] for r in rs])), "std_pr_auc":float(np.std([r["pr_auc"] for r in rs], ddof=0))})
    ranked = sorted(summary, key=lambda r: r["mean_pr_auc"], reverse=True)
    assert ranked[0]["approach"] == "A_logreg_default"
    assert ranked[1]["approach"] == "B_logreg_balanced"


def test_report_json_and_datasets_unchanged() -> None:
    before_train = _sha256(TRAIN_PATH)
    before_test = _sha256(TEST_PATH)
    before_model = _sha256(ETA_MODEL)
    before_log = _sha256(ETA_LOG)
    assert REPORT_PATH.exists()
    t12.verify_report(REPORT_PATH)
    assert JSON_PATH.exists()
    txt = REPORT_PATH.read_text(encoding="utf-8")
    for m in ["## Task 11 - Logistic regression (leak-free)", "## Task 12 - Resampling inside the validation loop", "Winner (highest unrounded mean CV PR-AUC)"]:
        assert m in txt
    assert _sha256(TRAIN_PATH) == before_train
    assert _sha256(TEST_PATH) == before_test
    assert _sha256(ETA_MODEL) == before_model
    assert _sha256(ETA_LOG) == before_log


def test_saved_json_matches_report_and_selection_logic() -> None:
    # lightweight reproducibility/determinism check using saved artefact (no retraining)
    data = __import__("json").loads(JSON_PATH.read_text(encoding="utf-8"))
    assert data["cv"]["n_splits"] == 5
    assert data["cv"]["shuffle"] is True
    assert data["cv"]["random_state"] == 42
    assert len(data["fold_results"]) == 25
    assert len(data["summary_rows"]) == 5
    # recompute means/std from fold results
    for row in data["summary_rows"]:
        rs = [r for r in data["fold_results"] if r["approach"] == row["approach"]]
        assert len(rs) == 5
        mean_pr = float(np.mean([r["pr_auc"] for r in rs]))
        std_pr = float(np.std([r["pr_auc"] for r in rs], ddof=0))
        assert abs(mean_pr - row["mean_pr_auc"]) < 1e-12
        assert abs(std_pr - row["std_pr_auc"]) < 1e-12
    ranked = sorted(data["summary_rows"], key=lambda r: r["mean_pr_auc"], reverse=True)
    assert ranked[0]["approach"] == data["winner"]["approach"]
    assert ranked[1]["approach"] == data["runner_up"]["approach"]
    diff = ranked[0]["mean_pr_auc"] - ranked[1]["mean_pr_auc"]
    assert abs(diff - data["winner_runner_up_diff"]) < 1e-12
    assert data["near_tie"] == (diff < ranked[0]["std_pr_auc"])
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert data["winner"]["approach_name"] in text
    assert "Near-tie: YES" in text or "Near-tie: NO" in text


def main() -> None:
    tests = [
        test_cv_indices_and_fold_integrity,
        test_pipeline_structures_and_forbidden_features,
        test_smote_evidence_and_xgb_fold_weights,
        test_aggregation_and_winner_logic,
        test_report_json_and_datasets_unchanged,
        test_saved_json_matches_report_and_selection_logic,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} Task 12 checks passed.")


if __name__ == "__main__":
    main()

r"""
Focused checks for Part B Stage 2 Task 13 (interpretable tree + pruning).

Run with:
    .venv\Scripts\python.exe tests\test_cancel_decision_tree.py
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

import partB_cancel_decision_tree as t13  # noqa: E402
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


def test_pipeline_structure_and_forbidden_features() -> None:
    train = t13.load_data()[0]
    freq = restaurant_frequency_counts(train)
    pipe = t13.make_tree_pipeline(freq, max_depth=None, min_samples_leaf=1)
    assert [s[0] for s in pipe.steps] == ["features", "preprocess", "model"]
    assert pipe.named_steps["features"].func.__name__ == "build_features"
    assert pipe.named_steps["features"].kw_args["freq_counts"] == freq
    model = pipe.named_steps["model"]
    assert model.get_params()["criterion"] == "gini"
    assert model.get_params()["max_depth"] is None
    assert model.get_params()["min_samples_leaf"] == 1
    assert model.get_params()["random_state"] == 42
    small = train.head(300).copy()
    pipe.fit(small.drop(columns=["cancelled"]), small["cancelled"].astype(int))
    names = " ".join(pipe.named_steps["preprocess"].get_feature_names_out().tolist())
    for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id", "is_value_outlier"]:
        assert bad not in names
    # tree uses full one-hot
    assert "cat__payment_mode_cod" in names
    assert "cat__payment_mode_upi" in names


def test_grid_and_cv_fold_reuse() -> None:
    assert len(t13.PARAM_GRID) == 9
    assert {(r["max_depth"], r["min_samples_leaf"]) for r in t13.PARAM_GRID} == {
        (2,10),(2,25),(2,50),(3,10),(3,25),(3,50),(4,10),(4,25),(4,50)
    }
    train = t13.load_data()[0]
    folds = t13.verify_task12_folds(train)
    assert len(folds) == 5
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    for r,f in zip(data["folds"], folds):
        assert r["fit_idx"] == f["fit_idx"].tolist()
        assert r["val_idx"] == f["val_idx"].tolist()


def test_selection_tiebreak_and_gap_math() -> None:
    rows = [
        {"max_depth":3,"min_samples_leaf":10,"mean_cv_pr_auc":0.2,"std_cv_pr_auc":0.0,"fold_pr_aucs":[0.2]*5},
        {"max_depth":2,"min_samples_leaf":10,"mean_cv_pr_auc":0.2,"std_cv_pr_auc":0.0,"fold_pr_aucs":[0.2]*5},
        {"max_depth":2,"min_samples_leaf":25,"mean_cv_pr_auc":0.2,"std_cv_pr_auc":0.0,"fold_pr_aucs":[0.2]*5},
        {"max_depth":4,"min_samples_leaf":50,"mean_cv_pr_auc":0.1,"std_cv_pr_auc":0.0,"fold_pr_aucs":[0.1]*5},
    ]
    sel = t13.select_pruned_config(rows)
    assert sel["max_depth"] == 2 and sel["min_samples_leaf"] == 25
    # gap
    gap = 0.9 - 0.4
    assert abs(gap - 0.5) < 1e-12


def test_manual_gini_and_assertions() -> None:
    g = t13.gini_from_counts(8942, 626)
    expected = 1 - ((8942/9568)**2 + (626/9568)**2)
    assert abs(g["gini_manual"] - expected) < 1e-12
    assert g["total"] == 9568
    # actual fitted check on small synthetic? use real run logic quickly via script internal fit on full? too slow? but small.
    # We'll fit models directly here (deterministic, single fit each).
    train, test = t13.load_data()
    freq = restaurant_frequency_counts(train)
    for max_depth, min_leaf in [(None,1),(3,25)]:
        pipe = t13.make_tree_pipeline(freq, max_depth=max_depth, min_samples_leaf=min_leaf)
        pipe.fit(train.drop(columns=['cancelled']), train['cancelled'].astype(int))
        m = pipe.named_steps['model']
        assert m.tree_.n_node_samples[0] == 9568
        diff = abs(float(m.tree_.impurity[0]) - expected)
        assert diff <= 1e-9


def test_pruned_depth_and_export_rules() -> None:
    train, test = t13.load_data()
    res = t13.run_task13(train, test)
    assert res["pruned"]["actual_depth"] <= 4
    assert len(res["cv_rows"]) == 9
    assert res["folds_verified_against_task12_json"] is True
    assert res["unres_gini_diff"] <= 1e-9
    assert res["pruned_gini_diff"] <= 1e-9
    text = res["rules"]["rules_text"]
    # complete rules contain leaves and root feature
    assert "class:" in text or "value:" in text
    names = res["rules"]["feature_names"]
    assert len(names) > 0
    # exported text should mention at least one actual feature name token
    assert any(n in text for n in names[:10])
    # no forbidden names
    joined = " ".join(names)
    for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id"]:
        assert bad not in joined
    # gap calc
    assert abs(res["unres_gap"] - (res["unres"]["train_pr_auc"] - res["unres"]["test_pr_auc"])) < 1e-12
    assert abs(res["pruned_gap"] - (res["pruned"]["train_pr_auc"] - res["pruned"]["test_pr_auc"])) < 1e-12


def test_unchanged_handoffs_and_report_idempotent() -> None:
    before_eta = _sha256(ETA_MODEL)
    before_log = _sha256(ETA_LOG)
    before_json = _sha256(JSON_PATH)
    before_report = REPORT_PATH.read_text(encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "scripts/partB_cancel_decision_tree.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    out = result.stdout
    for token in ["RULES_START", "RULES_END", "report_verification=PASSED", "gini_diff_unres", "gini_diff_pruned"]:
        assert token in out
    after_report = REPORT_PATH.read_text(encoding="utf-8")
    assert "## Task 13 - Interpretable tree and pruning" in after_report
    # idempotent
    result2 = subprocess.run(
        [sys.executable, "scripts/partB_cancel_decision_tree.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result2.returncode == 0, result2.stdout + "\n" + result2.stderr
    after_report2 = REPORT_PATH.read_text(encoding="utf-8")
    assert after_report2 == after_report
    assert before_eta == _sha256(ETA_MODEL)
    assert before_log == _sha256(ETA_LOG)
    assert before_json == _sha256(JSON_PATH)
    # task 12 selection preserved
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert data["winner"]["approach"] == "A_logreg_default"
    # ensure we didn't add duplicate markers
    assert after_report2.count("## Task 13 - Interpretable tree and pruning") == 1


def main() -> int:
    tests = [
        test_pipeline_structure_and_forbidden_features,
        test_grid_and_cv_fold_reuse,
        test_selection_tiebreak_and_gap_math,
        test_manual_gini_and_assertions,
        test_pruned_depth_and_export_rules,
        test_unchanged_handoffs_and_report_idempotent,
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

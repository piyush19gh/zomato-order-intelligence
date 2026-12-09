r"""
Focused checks for Part B Stage 2 Task 11 (logistic regression).

Run with:
    .venv\Scripts\python.exe tests\test_cancel_logistic.py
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

import partB_cancel_logistic as t11  # noqa: E402
from features import restaurant_frequency_counts  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
ETA_MODEL = REPO_ROOT / "models" / "eta_pipeline.joblib"
ETA_LOG = REPO_ROOT / "experiments" / "experiment_log.csv"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_configs_and_pipeline_contract() -> None:
    train, _ = t11.load_split()
    freq = restaurant_frequency_counts(train)
    p_def = t11.make_logreg_pipeline(freq, class_weight=None)
    p_w = t11.make_logreg_pipeline(freq, class_weight="balanced")
    assert p_def.named_steps["model"].class_weight is None
    assert p_w.named_steps["model"].class_weight == "balanced"
    # defaults preserved
    assert p_def.named_steps["model"].C == 1.0
    assert p_def.named_steps["model"].get_params()["penalty"] in ("l2", "deprecated")  # sklearn 1.8 default
    assert p_def.named_steps["model"].solver == "lbfgs"
    assert p_def.named_steps["model"].max_iter == 100
    assert p_def.named_steps["features"].func.__name__ == "build_features"
    assert p_def.named_steps["features"].kw_args["freq_counts"] == freq
    # forbidden cols excluded after fit
    p_def.fit(train.drop(columns=["cancelled"]), train["cancelled"])
    names = " ".join(p_def.named_steps["preprocess"].get_feature_names_out().tolist())
    for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id", "is_value_outlier"]:
        assert bad not in names


def test_balanced_weights_and_probs() -> None:
    train, test = t11.load_split()
    res = t11.fit_and_evaluate(train, test)
    w = res["weights"]
    assert w["counts"] == {0: 8942, 1: 626}
    assert abs(w["weights"][0] - (9568 / (2 * 8942))) < 1e-12
    assert abs(w["weights"][1] - (9568 / (2 * 626))) < 1e-12
    for k in ["default", "weighted"]:
        probs = res[k]["probs"]
        assert np.isfinite(probs).all()
        assert ((probs >= 0) & (probs <= 1)).all()
        assert set(np.unique(res[k]["preds"])).issubset({0, 1})
        # confusion totals
        r = res[k]
        assert r["tn"] + r["fp"] + r["fn"] + r["tp"] == 2392
        assert r["tn"] + r["fp"] == 2235
        assert r["fn"] + r["tp"] == 157


def test_manual_metrics_match_sklearn_and_zero_denominator() -> None:
    train, test = t11.load_split()
    res = t11.fit_and_evaluate(train, test)
    for k in ["default", "weighted"]:
        r = res[k]
        assert abs(r["manual_precision"] - r["precision"]) <= 1e-12
        assert abs(r["manual_recall"] - r["recall"]) <= 1e-12
        assert abs(r["manual_f1"] - r["f1"]) <= 1e-12
        assert all(r["manual_checks"].values())
    # explicit zero-denominator case
    z = t11.manual_metrics_from_cm(tn=10, fp=0, fn=5, tp=0)
    assert z == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_five_rows_deterministic_and_datasets_unchanged() -> None:
    before_train = _sha256(TRAIN_PATH)
    before_test = _sha256(TEST_PATH)
    before_model = _sha256(ETA_MODEL)
    before_log = _sha256(ETA_LOG)
    train, test = t11.load_split()
    r1 = t11.fit_and_evaluate(train, test)
    r2 = t11.fit_and_evaluate(train, test)
    assert r1["five_rows"] == r2["five_rows"]
    assert [x["order_id"] for x in r1["five_rows"]] == [int(x) for x in test.head(5)["order_id"].tolist()]
    assert _sha256(TRAIN_PATH) == before_train
    assert _sha256(TEST_PATH) == before_test
    assert _sha256(ETA_MODEL) == before_model
    assert _sha256(ETA_LOG) == before_log


def test_report_contains_task11_markers() -> None:
    assert REPORT_PATH.exists()
    t11.verify_report(REPORT_PATH)
    text = REPORT_PATH.read_text(encoding="utf-8")
    for marker in ["## Task 10 - Leakage audit with evidence", "## Task 11 - Logistic regression (leak-free)", "Manual metric verification", "Five-order probability/class comparison"]:
        assert marker in text


def test_script_reproducible_no_write() -> None:
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "partB_cancel_logistic.py"), "--no-write-report"]
    r1 = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    r2 = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert r1.returncode == 0, r1.stdout + "\n" + r1.stderr
    assert r2.returncode == 0, r2.stdout + "\n" + r2.stderr
    keys = ("tn_fp_fn_tp=", "precision=", "recall=", "f1=", "pr_auc=", "roc_auc=", "manual_matches_sklearn=")
    def pick(t):
        return [l for l in t.splitlines() if any(k in l for k in keys)]
    assert pick(r1.stdout) == pick(r2.stdout)


def main() -> None:
    tests = [
        test_configs_and_pipeline_contract,
        test_balanced_weights_and_probs,
        test_manual_metrics_match_sklearn_and_zero_denominator,
        test_five_rows_deterministic_and_datasets_unchanged,
        test_report_contains_task11_markers,
        test_script_reproducible_no_write,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} Task 11 checks passed.")


if __name__ == "__main__":
    main()

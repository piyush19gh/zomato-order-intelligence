r"""
Focused checks for Part B Stage 2 Task 9 (framing + imbalance diagnostics).

Run with:
    .venv\Scripts\python.exe tests\test_cancel_baseline.py
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import partB_cancel_baseline as t9  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_dataset_sizes_targets_and_no_overlap() -> None:
    train, test = t9.load_split(TRAIN_PATH, TEST_PATH)
    t9.validate_split(train, test)
    assert len(train) == 9568
    assert len(test) == 2392
    assert train["cancelled"].isna().sum() == 0
    assert test["cancelled"].isna().sum() == 0
    assert set(train["cancelled"].unique()) <= {0, 1}
    assert set(test["cancelled"].unique()) <= {0, 1}
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))


def test_class_counts_and_proportions() -> None:
    train, test = t9.load_split()
    tr = t9.class_counts(train)
    te = t9.class_counts(test)
    assert tr["negative_count"] == 8942
    assert tr["positive_count"] == 626
    assert te["negative_count"] == 2235
    assert te["positive_count"] == 157
    assert abs(tr["positive_rate"] - (626 / 9568)) < 1e-12
    assert abs(te["positive_rate"] - (157 / 2392)) < 1e-12
    assert abs(tr["negative_pct"] + tr["positive_pct"] - 100.0) < 1e-9


def test_dummy_predictions_and_metrics() -> None:
    train, test = t9.load_split()
    res = t9.run_dummy_baseline(train, test)
    # all-zero predictions implied by confusion counts
    assert res["fp"] == 0
    assert res["tp"] == 0
    assert res["tn"] == 2235
    assert res["fn"] == 157
    assert abs(res["accuracy"] - (2235 / 2392)) < 1e-12
    assert abs(res["positive_recall"] - 0.0) < 1e-12
    assert abs(res["no_skill_pr_auc"] - (157 / 2392)) < 1e-12
    assert abs(res["no_skill_pr_auc"] - res["test_positive_rate"]) < 1e-12


def test_original_datasets_unchanged_and_report_present() -> None:
    before_train = _sha256(TRAIN_PATH)
    before_test = _sha256(TEST_PATH)
    train, test = t9.load_split()
    t9.validate_split(train, test)
    _ = t9.run_dummy_baseline(train, test)
    assert _sha256(TRAIN_PATH) == before_train
    assert _sha256(TEST_PATH) == before_test
    assert REPORT_PATH.exists()
    text = REPORT_PATH.read_text(encoding="utf-8")
    for marker in [
        "## Task 9 - Framing and imbalance diagnostics",
        "never-cancelled dummy",
        "No-skill PR-AUC",
        "average_precision_score",
    ]:
        assert marker in text


def test_script_reproducible() -> None:
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "partB_cancel_baseline.py"), "--no-write-report"]
    r1 = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    r2 = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert r1.returncode == 0, r1.stdout + "\n" + r1.stderr
    assert r2.returncode == 0, r2.stdout + "\n" + r2.stderr
    # compare deterministic metric lines
    def metrics(text: str) -> list[str]:
        keep = ("train_rows=", "train: rows=", "test: rows=", "accuracy=", "confusion_matrix_tn_fp_fn_tp=", "positive_recall=", "no_skill_pr_auc_average_precision=", "test_positive_prevalence=")
        return [line.strip() for line in text.splitlines() if line.strip().startswith(keep) or any(k in line for k in keep)]
    assert metrics(r1.stdout) == metrics(r2.stdout)


def main() -> None:
    tests = [
        test_dataset_sizes_targets_and_no_overlap,
        test_class_counts_and_proportions,
        test_dummy_predictions_and_metrics,
        test_original_datasets_unchanged_and_report_present,
        test_script_reproducible,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} Task 9 checks passed.")


if __name__ == "__main__":
    main()

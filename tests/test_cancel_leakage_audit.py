r"""
Focused checks for Part B Stage 2 Task 10 (leakage audit with evidence).

Run with:
    .venv\Scripts\python.exe tests\test_cancel_leakage_audit.py
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import partB_cancel_leakage_audit as t10  # noqa: E402
from features import make_preprocessor, restaurant_frequency_counts, build_features  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
ETA_MODEL = REPO_ROOT / "models" / "eta_pipeline.joblib"
ETA_LOG = REPO_ROOT / "experiments" / "experiment_log.csv"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_demo_includes_leaky_features_and_valid_roc_auc() -> None:
    train, test = t10.load_split()
    t10.validate_split(train, test)
    demo = t10.run_leaky_demo(train, test)
    assert demo["has_refund_in_features"] is True
    assert demo["has_delivery_time_in_features"] is True
    assert demo["has_cancelled_in_features"] is False
    assert 0.0 <= demo["roc_auc"] <= 1.0
    assert demo["roc_auc"] > 0.95  # should be strongly inflated by leakage
    assert demo["n_train"] == 9568
    assert demo["n_test"] == 2392


def test_preprocessing_training_only_and_contract() -> None:
    train, _ = t10.load_split()
    freq = restaurant_frequency_counts(train)
    pipe = t10.make_leaky_demo_pipeline(freq)
    # not fitted yet: fit on train and ensure feature names come from train fit
    pipe.fit(train.drop(columns=["cancelled"]), train["cancelled"])
    names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    assert any("refund_issued" in n for n in names)
    assert any("delivery_time_min" in n for n in names)
    # FunctionTransformer structure preserved
    assert pipe.named_steps["features"].func.__name__ == "build_leaky_frame"
    assert "freq_counts" in pipe.named_steps["features"].kw_args
    assert pipe.named_steps["features"].kw_args["freq_counts"] == freq


def test_leak_free_feature_set_excludes_forbidden_columns() -> None:
    train, _ = t10.load_split()
    res = t10.verify_leak_free_contract(train)
    assert res["forbidden_present_in_lr_matrix"] == []
    assert res["forbidden_present_in_tree_matrix"] == []
    # engineered frame may passthrough raw cols, but selected matrices must not
    eng = build_features(train, restaurant_frequency_counts(train))
    prep = make_preprocessor(drop_first=True)
    X = prep.fit_transform(eng, train["cancelled"])
    cols = prep.get_feature_names_out().tolist()
    joined = " ".join(cols)
    for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id", "is_value_outlier"]:
        assert bad not in joined
    assert X.shape[0] == len(train)


def test_frozen_frequency_dict_and_datasets_unchanged() -> None:
    before_train = _sha256(TRAIN_PATH)
    before_test = _sha256(TEST_PATH)
    before_eta_model = _sha256(ETA_MODEL)
    before_eta_log = _sha256(ETA_LOG)
    train, _ = t10.load_split()
    freq = restaurant_frequency_counts(train)
    assert len(freq) == 240
    assert sum(freq.values()) == 9568
    # unseen maps to 0
    unseen = train.head(1).copy()
    unseen.loc[:, "restaurant_id"] = -999999
    eng = build_features(unseen, freq)
    assert float(eng["restaurant_freq"].iloc[0]) == 0.0
    # no mutation
    assert _sha256(TRAIN_PATH) == before_train
    assert _sha256(TEST_PATH) == before_test
    assert _sha256(ETA_MODEL) == before_eta_model
    assert _sha256(ETA_LOG) == before_eta_log


def test_report_contains_required_task10_items() -> None:
    assert REPORT_PATH.exists()
    t10.verify_report(REPORT_PATH)
    text = REPORT_PATH.read_text(encoding="utf-8")
    for marker in ["## Task 9 - Framing and imbalance diagnostics", "## Task 10 - Leakage audit with evidence", "ROC-AUC", "prep_time_min", "rider_load"]:
        assert marker in text


def test_script_reproducible_no_write() -> None:
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "partB_cancel_leakage_audit.py"), "--no-write-report"]
    r1 = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    r2 = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert r1.returncode == 0, r1.stdout + "\n" + r1.stderr
    assert r2.returncode == 0, r2.stdout + "\n" + r2.stderr
    keys = ("roc_auc_test_demo=", "leaky_feature_names_include_refund=", "leaky_feature_names_include_delivery_time=", "generator_has_leak_rule=")
    def pick(t):
        return [l for l in t.splitlines() if any(k in l for k in keys)]
    assert pick(r1.stdout) == pick(r2.stdout)


def main() -> None:
    tests = [
        test_demo_includes_leaky_features_and_valid_roc_auc,
        test_preprocessing_training_only_and_contract,
        test_leak_free_feature_set_excludes_forbidden_columns,
        test_frozen_frequency_dict_and_datasets_unchanged,
        test_report_contains_required_task10_items,
        test_script_reproducible_no_write,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} Task 10 checks passed.")


if __name__ == "__main__":
    main()

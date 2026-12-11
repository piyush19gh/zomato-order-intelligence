r"""
Focused checks for Part B Stage 2 Task 15 (SHAP explanation, XGBoost explanation model).

Run with:
    .venv\Scripts\python.exe tests\test_cancel_shap.py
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

import partB_cancel_shap as t15  # noqa: E402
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


def test_handoffs_and_model_config() -> None:
    h = t15.verify_handoffs()
    assert h["task12_winner"]["approach"] == "A_logreg_default"
    assert abs(h["task12_winner"]["mean_pr_auc"] - 0.265118297854) < 1e-9
    assert abs(float(h["threshold"]["threshold"]) - 0.09) < 1e-12
    train, _ = t15.load_data()
    pipe, freq, w = t15.fit_xgb_explanation_model(train)
    assert w == {"neg": 8942, "pos": 626, "scale_pos_weight": 8942/626}
    model = pipe.named_steps["model"]
    p = model.get_params()
    for k, v in t15.XGB_CONFIG.items():
        assert p[k] == v
    assert abs(p["scale_pos_weight"] - (8942/626)) < 1e-12
    assert [s[0] for s in pipe.steps] == ["features", "preprocess", "model"]
    assert pipe.named_steps["features"].func.__name__ == "build_features"
    assert pipe.named_steps["features"].kw_args["freq_counts"] == freq


def test_transform_alignment_and_forbidden_features() -> None:
    train, test = t15.load_data()
    pipe, freq, _ = t15.fit_xgb_explanation_model(train)
    tr = t15.transform_test(pipe, test, freq)
    assert tr["Xt"].shape[0] == 2392
    assert len(tr["feature_names"]) == tr["Xt"].shape[1]
    assert pipe.named_steps["model"].n_features_in_ == tr["Xt"].shape[1]
    names = " ".join(tr["feature_names"])
    for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id", "is_value_outlier"]:
        assert bad not in names
    assert tr["order_ids"] == test["order_id"].astype(str).tolist()


def test_shap_shape_and_global_importance() -> None:
    train, test = t15.load_data()
    pipe, freq, _ = t15.fit_xgb_explanation_model(train)
    tr = t15.transform_test(pipe, test, freq)
    shap_res = t15.compute_shap_values(pipe, tr["Xt"])
    vals = shap_res["values"]
    base = shap_res["base_values"]
    assert vals.shape == tr["Xt"].shape
    assert base.shape == (2392,)
    assert np.isfinite(vals).all()
    rows = t15.global_importance(vals, tr["feature_names"])
    assert len(rows) == vals.shape[1]
    # ranking is descending by mean abs
    means = [r["mean_abs_shap"] for r in rows]
    assert means == sorted(means, reverse=True)
    # manual check for first feature
    manual0 = float(np.mean(np.abs(vals[:, 0])))
    got0 = next(r["mean_abs_shap"] for r in rows if r["feature"] == tr["feature_names"][0])
    assert abs(manual0 - got0) < 1e-6


def test_selection_and_local_additivity() -> None:
    train, test = t15.load_data()
    pipe, freq, _ = t15.fit_xgb_explanation_model(train)
    tr = t15.transform_test(pipe, test, freq)
    Xt = tr["Xt"]
    model = pipe.named_steps["model"]
    raw_margin = model.predict(Xt, output_margin=True).astype(float)
    probs = model.predict_proba(Xt)[:, 1].astype(float)
    shap_res = t15.compute_shap_values(pipe, Xt)
    values = shap_res["values"]
    base = shap_res["base_values"]
    sel = t15.select_three_orders(test, probs, raw_margin, base)
    ids = [sel[k]["order_id"] for k in ["highest", "median", "lowest"]]
    assert len(set(ids)) == 3
    # highest/lowest by prob
    assert sel["highest"]["prob"] == float(np.max(probs))
    assert sel["lowest"]["prob"] == float(np.min(probs))
    for key in ["highest", "median", "lowest"]:
        case = t15.build_case(sel[key], values, tr["feature_names"], Xt, tr["engineered"], test, base, raw_margin, probs)
        add = case["additivity"]
        assert add["pass"]
        assert add["absolute_difference"] <= 1e-4
        # raw margin matches
        assert abs(add["actual_raw_margin"] - float(raw_margin[case["row_index"]])) < 1e-9
        # sigmoid consistency
        sig = 1/(1+np.exp(-add["actual_raw_margin"]))
        assert abs(sig - case["xgb_predicted_probability"]) < 1e-6
        # top3 sorted by abs
        abs_vals = [x["abs_shap_value"] for x in case["top3"]]
        assert abs_vals == sorted(abs_vals, reverse=True)
        # signed values preserved
        for t in case["top3"]:
            idxf = tr["feature_names"].index(t["feature"])
            assert abs(t["shap_value"] - float(values[case["row_index"], idxf])) < 1e-12


def test_report_and_handoffs_unchanged() -> None:
    before_eta = _sha256(ETA_MODEL)
    before_log = _sha256(ETA_LOG)
    before_task12 = _sha256(JSON_PATH)
    before_thresh = _sha256(THRESHOLD_PATH)
    before_train = _sha256(TRAIN_PATH)
    before_test = _sha256(TEST_PATH)
    before_report = REPORT_PATH.read_text(encoding="utf-8")
    result = subprocess.run([sys.executable, "scripts/partB_cancel_shap.py"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    out = result.stdout
    for token in ["report_verification=PASSED", "case=highest", "case=median", "case=lowest", "abs_diff="]:
        assert token in out
    after_report = REPORT_PATH.read_text(encoding="utf-8")
    assert after_report == before_report
    assert before_eta == _sha256(ETA_MODEL)
    assert before_log == _sha256(ETA_LOG)
    assert before_task12 == _sha256(JSON_PATH)
    assert before_thresh == _sha256(THRESHOLD_PATH)
    assert before_train == _sha256(TRAIN_PATH)
    assert before_test == _sha256(TEST_PATH)
    t12d = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert t12d["winner"]["approach"] == "A_logreg_default"
    th = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    assert abs(float(th["threshold"]) - 0.09) < 1e-12
    assert "## Task 15 - Explanation with SHAP (XGBoost explanation model)" in after_report
    assert after_report.count("## Task 15 - Explanation with SHAP (XGBoost explanation model)") == 1


def main() -> int:
    tests = [
        test_handoffs_and_model_config,
        test_transform_alignment_and_forbidden_features,
        test_shap_shape_and_global_importance,
        test_selection_and_local_additivity,
        test_report_and_handoffs_unchanged,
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

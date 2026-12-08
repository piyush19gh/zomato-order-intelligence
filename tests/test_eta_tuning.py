"""
Focused checks for Part B Stage 1 task 6 (tuning + experiment tracking).

Run with:
    .venv\\Scripts\\python.exe tests\\test_eta_tuning.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from features import eta_validation_split, restaurant_frequency_counts  # noqa: E402
import partB_eta_tuning as tuning  # noqa: E402
import partB_eta_regularisation as reg  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
LOG_PATH = REPO_ROOT / "experiments" / "experiment_log.csv"
TRAIN = pd.read_csv(TRAIN_PATH)
SMALL = TRAIN.head(300).reset_index(drop=True)


def test_split_reused_and_reproducible() -> None:
    a1, b1 = eta_validation_split(TRAIN)
    a2, b2 = eta_validation_split(TRAIN)
    pd.testing.assert_frame_equal(a1, a2)
    pd.testing.assert_frame_equal(b1, b2)
    assert len(a1) == 7654 and len(b1) == 1914


def test_data_version_hash() -> None:
    h1 = tuning.compute_data_version(TRAIN_PATH)
    h2 = tuning.compute_data_version(TRAIN_PATH)
    assert h1 == h2
    assert len(h1) == 64
    int(h1, 16)


def test_random_search_has_20_distinct_configs() -> None:
    space = tuning.xgb_param_space()
    from sklearn.model_selection import ParameterSampler
    sampler = list(ParameterSampler(space, n_iter=20, random_state=42))
    assert len(sampler) == 20
    keys = [json.dumps(p, sort_keys=True, default=str) for p in sampler]
    assert len(set(keys)) == 20
    # required keys present
    required = {"model__n_estimators","model__max_depth","model__learning_rate","model__subsample","model__colsample_bytree","model__min_child_weight"}
    for p in sampler:
        assert required.issubset(p.keys())


def test_no_early_stopping_in_cv_estimators() -> None:
    # the tuning module's xgb search uses plain XGBRegressor without early_stopping_rounds
    base = tuning.XGBRegressor(objective="reg:squarederror", eval_metric="rmse", random_state=42, tree_method="hist", n_jobs=1)
    params = base.get_params()
    assert params.get("early_stopping_rounds") in (None, 0, False)
    # random search builder creates no early stopping
    # evaluate_single / cv use clone; ensure CV helper has no fit_params for early stopping
    import inspect
    src = inspect.getsource(tuning.log_random_search_xgb)
    assert "early_stopping_rounds" not in src
    src2 = inspect.getsource(tuning.cv_on_fitting)
    assert "early_stopping_rounds" not in src2


def test_log_schema_and_rules_if_present() -> None:
    assert LOG_PATH.exists(), "experiments/experiment_log.csv must exist after running task 6 script"
    log = pd.read_csv(LOG_PATH)
    assert list(log.columns) == tuning.COLUMNS
    assert len(log) >= 12
    assert log["run_id"].is_unique
    assert (log["run_id"] == "FINAL").sum() == 1
    # data version
    assert log["data_version"].nunique() == 1
    dv = str(log["data_version"].iloc[0])
    assert len(dv) == 64
    int(dv, 16)
    assert dv == tuning.compute_data_version(TRAIN_PATH)
    # params json valid
    for p in log["params_json"]:
        obj = json.loads(p)
        assert isinstance(obj, dict)
    # non-final test metrics empty
    non_final = log[log["run_id"] != "FINAL"]
    for col in ["test_rmse", "test_mae", "test_r2"]:
        assert non_final[col].isna().all() or (non_final[col].astype(str).str.strip() == "").all()
    # final has test metrics
    final = log[log["run_id"] == "FINAL"].iloc[0]
    for col in ["test_rmse", "test_mae", "test_r2"]:
        assert str(final[col]).strip() != ""
        float(final[col])
    # positive metrics
    assert (log["cv_rmse_mean"] > 0).all()
    assert (log["val_rmse"] > 0).all()
    # >=20 random search configs
    rs = log[log["run_id"].astype(str).str.startswith("xgb-rs-")]
    assert len(rs) == 20
    # no baseline/random forest test reporting figures in log as rows named baseline/rf-test
    assert not log["run_id"].astype(str).str.contains("baseline").any()


def test_final_selected_by_val_rmse() -> None:
    log = pd.read_csv(LOG_PATH)
    non_final = log[log["run_id"] != "FINAL"].copy()
    best = non_final.loc[non_final["val_rmse"].idxmin()]
    final = log[log["run_id"] == "FINAL"].iloc[0]
    assert float(final["val_rmse"]) == float(best["val_rmse"])
    # same model family/config as best (or equivalent)
    assert final["model"] == best["model"]
    assert json.loads(final["params_json"]) == json.loads(best["params_json"])


def test_selection_uses_validation_not_test() -> None:
    src = Path(REPO_ROOT / "scripts" / "partB_eta_tuning.py").read_text(encoding="utf-8")
    # test is read but only used after selection block; ensure no test in CV functions
    assert "cross_val_score" in src
    assert "val_rmse_on_split" in src
    # final evaluation happens after "selected" is determined
    assert src.index("selected_name = best[\"model\"]") < src.index("final_pipe.fit(train")


def test_small_cv_and_val_smoke() -> None:
    fit, val = eta_validation_split(SMALL)
    freq = restaurant_frequency_counts(SMALL)
    pipe = tuning.make_linear_pipeline(Ridge(alpha=1.0), freq)
    cv_mean, cv_std = tuning.cv_on_fitting(pipe, fit)
    v = tuning.val_rmse_on_split(pipe, fit, val)
    assert np.isfinite(cv_mean) and cv_mean > 0
    assert np.isfinite(cv_std) and cv_std >= 0
    assert np.isfinite(v) and v > 0


def main() -> None:
    tests = [
        test_split_reused_and_reproducible,
        test_data_version_hash,
        test_random_search_has_20_distinct_configs,
        test_no_early_stopping_in_cv_estimators,
        test_small_cv_and_val_smoke,
        test_log_schema_and_rules_if_present,
        test_final_selected_by_val_rmse,
        test_selection_uses_validation_not_test,
    ]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} Stage 1 task 6 tuning checks passed.")


if __name__ == "__main__":
    main()

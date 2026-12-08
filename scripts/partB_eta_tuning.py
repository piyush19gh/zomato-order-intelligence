"""
Part B Stage 1 - task 6: validation protocol, tuning and experiment tracking.

Protocol (assignment):
- Reuse eta_validation_split (80/20, random_state=42, no stratification).
- Tune/compare using CV on the 80% fitting partition only; validation RMSE is
  computed on the held-out 20% validation partition from a fit on the 80% fit part.
- test set is used exactly once for the single chosen model after selection.
- No early stopping inside CV estimators. XGBoost tuning uses randomized search
  (20 configs) on the fitting partition without early stopping.

Outputs:
- experiments/experiment_log.csv
- minimal handoff models/task6_eta_handoff.joblib (not the official Task 8 artefact)
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, ParameterSampler, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from features import (  # noqa: E402
    eta_validation_split,
    make_feature_step,
    make_preprocessor,
    restaurant_frequency_counts,
)
import partB_eta_regularisation as reg  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
EXPERIMENT_LOG_PATH = REPO_ROOT / "experiments" / "experiment_log.csv"
HANDOFF_PATH = REPO_ROOT / "models" / "task6_eta_handoff.joblib"
TARGET = "delivery_time_min"
CV_FOLDS = 5
CV_RANDOM_STATE = 42
SCORING = "neg_root_mean_squared_error"
RANDOM_SEARCH_N = 20
RANDOM_SEARCH_SEED = 42

COLUMNS = [
    "run_id", "model", "data_version", "params_json",
    "cv_rmse_mean", "cv_rmse_std", "val_rmse",
    "test_rmse", "test_mae", "test_r2", "notes",
]


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def compute_data_version(path: Path = TRAIN_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_cv() -> KFold:
    return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_RANDOM_STATE)


def make_linear_pipeline(model: object, freq_counts: dict) -> Pipeline:
    return Pipeline([
        ("features", make_feature_step(freq_counts)),
        ("preprocess", make_preprocessor(drop_first=True)),
        ("model", model),
    ])


def make_tree_pipeline(model: object, freq_counts: dict) -> Pipeline:
    return Pipeline([
        ("features", make_feature_step(freq_counts)),
        ("preprocess", make_preprocessor(drop_first=False)),
        ("model", model),
    ])


def json_params(params: dict) -> str:
    clean = {}
    for k, v in params.items():
        key = k.replace("model__", "")
        if isinstance(v, (np.integer,)):
            clean[key] = int(v)
        elif isinstance(v, (np.floating,)):
            clean[key] = float(v)
        else:
            clean[key] = v
    return json.dumps(clean, sort_keys=True)


def cv_on_fitting(pipeline: Pipeline, fit_part: pd.DataFrame) -> tuple[float, float]:
    scores = cross_val_score(
        pipeline, fit_part, fit_part[TARGET],
        cv=make_cv(), scoring=SCORING, n_jobs=1,
    )
    fold_rmse = -np.asarray(scores, dtype=float)
    return float(fold_rmse.mean()), float(fold_rmse.std())


def val_rmse_on_split(pipeline: Pipeline, fit_part: pd.DataFrame, val_part: pd.DataFrame) -> float:
    model = clone(pipeline)
    model.fit(fit_part, fit_part[TARGET])
    pred = model.predict(val_part)
    return rmse(val_part[TARGET], pred)


def row(run_id, model, data_version, params, cv_mean, cv_std, val_rmse_v, notes, test_rmse="", test_mae="", test_r2=""):
    return {
        "run_id": run_id,
        "model": model,
        "data_version": data_version,
        "params_json": json_params(params),
        "cv_rmse_mean": round(float(cv_mean), 6),
        "cv_rmse_std": round(float(cv_std), 6),
        "val_rmse": round(float(val_rmse_v), 6),
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2,
        "notes": notes,
    }


def log_grid_search(name: str, estimator, param_grid: dict, fit_part: pd.DataFrame, val_part: pd.DataFrame,
                    freq_counts: dict, data_version: str, run_prefix: str, make_pipe, notes_prefix: str) -> list[dict]:
    pipeline = make_pipe(estimator, freq_counts)
    search = GridSearchCV(
        estimator=pipeline, param_grid=param_grid, scoring=SCORING,
        cv=make_cv(), refit=False, n_jobs=1, return_train_score=False,
    )
    search.fit(fit_part, fit_part[TARGET])
    rows = []
    results = search.cv_results_
    for i in range(len(results["params"])):
        params = results["params"][i]
        cv_mean = float(-results["mean_test_score"][i])
        cv_std = float(results["std_test_score"][i])
        # fit on 80% fit part for val RMSE
        cand = make_pipe(clone(estimator), freq_counts)
        cand.set_params(**params)
        v_rmse = val_rmse_on_split(cand, fit_part, val_part)
        rows.append(row(
            run_id=f"{run_prefix}-{i+1:02d}",
            model=name,
            data_version=data_version,
            params=params,
            cv_mean=cv_mean,
            cv_std=cv_std,
            val_rmse_v=v_rmse,
            notes=f"{notes_prefix}; candidate {i+1}/{len(results['params'])}",
        ))
    return rows


def xgb_param_space() -> dict:
    # Reasonable CPU-friendly space; no early stopping.
    return {
        "model__n_estimators": [100, 200, 300, 500, 800],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__min_child_weight": [1, 3, 5, 10],
    }


def log_random_search_xgb(fit_part: pd.DataFrame, val_part: pd.DataFrame, freq_counts: dict, data_version: str) -> list[dict]:
    base = XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse", random_state=42, tree_method="hist", n_jobs=1,
    )
    pipeline = make_tree_pipeline(base, freq_counts)
    space = xgb_param_space()
    sampler = list(ParameterSampler(space, n_iter=RANDOM_SEARCH_N, random_state=RANDOM_SEARCH_SEED))
    # ensure distinct
    seen = set()
    distinct = []
    for p in sampler:
        key = json.dumps(p, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            distinct.append(p)
    # if any duplicates (unlikely), sample more deterministically
    extra_seed = RANDOM_SEARCH_SEED + 1
    while len(distinct) < RANDOM_SEARCH_N:
        for p in ParameterSampler(space, n_iter=RANDOM_SEARCH_N, random_state=extra_seed):
            key = json.dumps(p, sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                distinct.append(p)
                if len(distinct) == RANDOM_SEARCH_N:
                    break
        extra_seed += 1
    assert len(distinct) == RANDOM_SEARCH_N

    rows = []
    cv = make_cv()
    for i, params in enumerate(distinct, start=1):
        cand = make_tree_pipeline(XGBRegressor(
            objective="reg:squarederror", eval_metric="rmse", random_state=42, tree_method="hist", n_jobs=1,
        ), freq_counts)
        cand.set_params(**params)
        scores = cross_val_score(cand, fit_part, fit_part[TARGET], cv=cv, scoring=SCORING, n_jobs=1)
        fold_rmse = -np.asarray(scores, dtype=float)
        v_rmse = val_rmse_on_split(clone(cand), fit_part, val_part)
        rows.append(row(
            run_id=f"xgb-rs-{i:02d}",
            model="XGBoost",
            data_version=data_version,
            params=params,
            cv_mean=float(fold_rmse.mean()),
            cv_std=float(fold_rmse.std()),
            val_rmse_v=v_rmse,
            notes=f"Task 6 randomized-search candidate {i}/{RANDOM_SEARCH_N} (no early stopping, CV on 80% fit partition)",
        ))
    return rows


def evaluate_single(name: str, pipeline: Pipeline, fit_part: pd.DataFrame, val_part: pd.DataFrame,
                    data_version: str, run_id: str, params: dict, notes: str) -> dict:
    cv_mean, cv_std = cv_on_fitting(clone(pipeline), fit_part)
    v_rmse = val_rmse_on_split(clone(pipeline), fit_part, val_part)
    return row(run_id, name, data_version, params, cv_mean, cv_std, v_rmse, notes)


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    freq_counts = restaurant_frequency_counts(train)
    fit_part, val_part = eta_validation_split(train)
    data_version = compute_data_version(TRAIN_PATH)

    print("Part B Stage 1 - task 6: tuning and experiment tracking")
    print(f"  train rows={len(train)} fit={len(fit_part)} val={len(val_part)} test={len(test)}")
    print(f"  data_version={data_version}")

    rows: list[dict] = []

    # Comparison baselines/configs (Tasks 3/5) evaluated under Task 6 protocol (CV on fit partition)
    rows.append(evaluate_single(
        "LinearRegression",
        make_linear_pipeline(LinearRegression(), freq_counts),
        fit_part, val_part, data_version, "cmp-linear-01",
        {},
        "Task 3 baseline linear model; CV/val under Task 6 protocol (80% fit partition)"
    ))

    # KNN: reuse Task 3 odd-k selection by CV on fitting partition.
    knn_cv_rows = []
    for k in list(range(3, 32, 2)):
        pipe = make_linear_pipeline(KNeighborsRegressor(n_neighbors=k, n_jobs=-1), freq_counts)
        cv_mean, cv_std = cv_on_fitting(pipe, fit_part)
        v_rmse = val_rmse_on_split(pipe, fit_part, val_part)
        knn_cv_rows.append((k, cv_mean, cv_std, v_rmse))
        rows.append(row(f"knn-cv-{k:02d}", "KNN", data_version, {"n_neighbors": k, "n_jobs": -1}, cv_mean, cv_std, v_rmse,
                        f"Task 3 KNN odd-k sweep on 80% fit partition; k={k}"))
    best_k = min(knn_cv_rows, key=lambda x: x[1])[0]
    print(f"  best KNN k={best_k}")

    # Regularisation exhaustive grids (Task 4 methodology) on fitting partition
    rows += log_grid_search("Ridge", Ridge(), {"model__alpha": reg.ALPHA_GRID}, fit_part, val_part, freq_counts, data_version,
                            "ridge-gs", make_linear_pipeline, "Task 4/6 exhaustive Ridge grid on 80% fit partition")
    rows += log_grid_search("Lasso", Lasso(max_iter=reg.MAX_ITER), {"model__alpha": reg.ALPHA_GRID}, fit_part, val_part, freq_counts, data_version,
                            "lasso-gs", make_linear_pipeline, "Task 4/6 exhaustive Lasso grid on 80% fit partition")
    rows += log_grid_search("ElasticNet", ElasticNet(max_iter=reg.MAX_ITER),
                            {"model__alpha": reg.ALPHA_GRID, "model__l1_ratio": reg.L1_RATIOS},
                            fit_part, val_part, freq_counts, data_version,
                            "elasticnet-gs", make_linear_pipeline, "Task 4/6 exhaustive ElasticNet grid on 80% fit partition")

    # Random Forest task-5 config comparison
    rf_params = {"n_estimators": 200, "min_samples_leaf": 10, "bootstrap": True, "oob_score": False, "random_state": 42, "n_jobs": 1}
    rows.append(evaluate_single(
        "RandomForest", make_tree_pipeline(RandomForestRegressor(**rf_params), freq_counts),
        fit_part, val_part, data_version, "rf-cmp-01", rf_params,
        "Task 5 Random Forest config; CV/val under Task 6 protocol (oob_score off for CV comparability)"
    ))

    # XGBoost task-5 config comparison (no early stopping in this CV/comparison fit)
    xgb_task5 = {"n_estimators": 1000, "learning_rate": 0.05, "max_depth": 6, "subsample": 1.0, "colsample_bytree": 1.0,
                 "min_child_weight": 1, "objective": "reg:squarederror", "eval_metric": "rmse", "random_state": 42, "tree_method": "hist", "n_jobs": 1}
    rows.append(evaluate_single(
        "XGBoost", make_tree_pipeline(XGBRegressor(**xgb_task5), freq_counts),
        fit_part, val_part, data_version, "xgb-task5-01", xgb_task5,
        "Task 5 XGBoost config but no early stopping for CV/comparison protocol"
    ))

    # Randomized search XGBoost (20 configs)
    rows += log_random_search_xgb(fit_part, val_part, freq_counts, data_version)

    # Validate log basics
    run_ids = [r["run_id"] for r in rows]
    assert len(run_ids) == len(set(run_ids))
    assert len(rows) >= 12
    # ensure >=20 random search configs present
    rs_rows = [r for r in rows if r["run_id"].startswith("xgb-rs-")]
    assert len(rs_rows) == RANDOM_SEARCH_N

    # Select final model by validation RMSE only
    best = min(rows, key=lambda r: (float(r["val_rmse"]), float(r["cv_rmse_mean"])))
    print(f"  selected={best['model']} run_id={best['run_id']} val_rmse={best['val_rmse']}")

    # Build selected pipeline
    best_params = json.loads(best["params_json"])
    if best["model"] == "LinearRegression":
        selected_pipe = make_linear_pipeline(LinearRegression(**best_params), freq_counts)
    elif best["model"] == "KNN":
        selected_pipe = make_linear_pipeline(KNeighborsRegressor(**best_params), freq_counts)
    elif best["model"] == "Ridge":
        selected_pipe = make_linear_pipeline(Ridge(**best_params), freq_counts)
    elif best["model"] == "Lasso":
        selected_pipe = make_linear_pipeline(Lasso(max_iter=reg.MAX_ITER, **best_params), freq_counts)
    elif best["model"] == "ElasticNet":
        selected_pipe = make_linear_pipeline(ElasticNet(max_iter=reg.MAX_ITER, **best_params), freq_counts)
    elif best["model"] == "RandomForest":
        selected_pipe = make_tree_pipeline(RandomForestRegressor(**best_params), freq_counts)
    elif best["model"] == "XGBoost":
        fixed = {"objective": "reg:squarederror", "eval_metric": "rmse", "random_state": 42, "tree_method": "hist", "n_jobs": 1}
        fixed.update(best_params)
        selected_pipe = make_tree_pipeline(XGBRegressor(**fixed), freq_counts)
    else:
        raise ValueError(best["model"])

    # Record selection decision before touching test (selection already made by val_rmse above)
    selected_name = best["model"]
    selected_run_id = best["run_id"]
    selected_val_rmse = float(best["val_rmse"])
    selected_cv_mean = float(best["cv_rmse_mean"])
    selected_cv_std = float(best["cv_rmse_std"])
    selected_params = best_params

    # Refit chosen pipeline on full train and evaluate once on test
    final_pipe = clone(selected_pipe)
    final_pipe.fit(train, train[TARGET])
    test_pred = np.asarray(final_pipe.predict(test), dtype=float)
    test_rmse = rmse(test[TARGET].to_numpy(), test_pred)
    test_mae = float(mean_absolute_error(test[TARGET].to_numpy(), test_pred))
    test_r2 = float(r2_score(test[TARGET].to_numpy(), test_pred))

    # Baseline comparison (from baseline script logic)
    baseline_pred = np.full(len(test), float(train[TARGET].mean()))
    baseline_test_rmse = rmse(test[TARGET].to_numpy(), baseline_pred)
    improvement_pct = (baseline_test_rmse - test_rmse) / baseline_test_rmse * 100.0

    final_row = row(
        run_id="FINAL",
        model=selected_name,
        data_version=data_version,
        params=selected_params,
        cv_mean=selected_cv_mean,
        cv_std=selected_cv_std,
        val_rmse_v=selected_val_rmse,
        notes=(
            f"Selected by lowest validation RMSE on the same 80/20 split (fit=80%, val=20%, random_state=42). "
            f"Source run={selected_run_id}. Refit on full train.csv; evaluated once on test.csv. "
            f"Baseline test RMSE={baseline_test_rmse:.6f}; improvement={improvement_pct:.2f}%."
        ),
        test_rmse=round(test_rmse, 6),
        test_mae=round(test_mae, 6),
        test_r2=round(test_r2, 6),
    )
    rows.append(final_row)

    # Final log validations
    log_df = pd.DataFrame(rows, columns=COLUMNS)
    assert log_df["run_id"].is_unique
    assert (log_df["run_id"] == "FINAL").sum() == 1
    assert len(log_df) >= 12
    # all non-final test metrics empty
    non_final = log_df[log_df["run_id"] != "FINAL"]
    for col in ["test_rmse", "test_mae", "test_r2"]:
        assert (non_final[col].astype(str) == "").all()
    # final has test metrics
    final_mask = log_df["run_id"] == "FINAL"
    for col in ["test_rmse", "test_mae", "test_r2"]:
        assert str(log_df.loc[final_mask, col].iloc[0]) != ""
    # data version same
    assert log_df["data_version"].nunique() == 1
    assert len(data_version) == 64
    # params json valid
    for p in log_df["params_json"]:
        json.loads(p)

    EXPERIMENT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(EXPERIMENT_LOG_PATH, index=False)

    # Minimal handoff for Tasks 7/8 (not official models/eta_pipeline.joblib)
    handoff = {
        "task": 6,
        "data_version": data_version,
        "split": {"test_size": 0.2, "random_state": 42, "stratified": False},
        "selected_model": selected_name,
        "selected_params": selected_params,
        "selected_run_id": selected_run_id,
        "selection_metric": "val_rmse",
        "selection_val_rmse": selected_val_rmse,
        "selection_cv_rmse_mean": selected_cv_mean,
        "selection_cv_rmse_std": selected_cv_std,
        "baseline_test_rmse": baseline_test_rmse,
        "test_metrics": {"rmse": test_rmse, "mae": test_mae, "r2": test_r2},
        "improvement_pct": improvement_pct,
        "fitted_pipeline_full_train": final_pipe,
        "test_predictions": test_pred,
        "test_actual": test[TARGET].to_numpy(dtype=float),
        "note": "Handoff only; official Task 8 artefact is models/eta_pipeline.joblib (not created here).",
    }
    joblib.dump(handoff, HANDOFF_PATH)

    print(f"  experiment_log_rows={len(log_df)}")
    print(f"  final_test_rmse={test_rmse:.6f} mae={test_mae:.6f} r2={test_r2:.6f}")
    print(f"  baseline_test_rmse={baseline_test_rmse:.6f} improvement={improvement_pct:.2f}%")
    print(f"  wrote {EXPERIMENT_LOG_PATH}")
    print(f"  wrote {HANDOFF_PATH}")


if __name__ == "__main__":
    main()

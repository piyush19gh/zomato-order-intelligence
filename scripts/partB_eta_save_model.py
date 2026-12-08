"""
Part B Stage 1 - task 8: save final ETA model artefact.

Loads the frozen Task 6 handoff, verifies identity, extracts the fitted
full-train pipeline, saves it as the official artefact, then reloads and verifies
predictions/serialization consistency.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from features import build_features, restaurant_frequency_counts  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
HANDOFF_PATH = REPO_ROOT / "models" / "task6_eta_handoff.joblib"
LOG_PATH = REPO_ROOT / "experiments" / "experiment_log.csv"
MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
TARGET = "delivery_time_min"
EXPECTED_MODEL = "Lasso"
EXPECTED_ALPHA = 0.002154434690031882
EXPECTED_DATA_VERSION = "4492ba5574bcfd0f8540cc34d732dcbd7dcfe8293f82bfdc4157df09671a36f7"
MAX_BYTES = 25 * 1024 * 1024
TOL = 1e-9


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_handoff(handoff: dict, train: pd.DataFrame) -> None:
    log = pd.read_csv(LOG_PATH)
    final = log[log["run_id"] == "FINAL"].iloc[0]
    assert handoff["selected_model"] == EXPECTED_MODEL == str(final["model"])
    assert np.isclose(float(handoff["selected_params"]["alpha"]), EXPECTED_ALPHA)
    assert np.isclose(float(json.loads(final["params_json"])["alpha"]), EXPECTED_ALPHA)
    assert handoff["data_version"] == EXPECTED_DATA_VERSION == str(final["data_version"])
    assert sha256_file(TRAIN_PATH) == EXPECTED_DATA_VERSION
    assert len(train) == 9568
    assert handoff["test_metrics"]["rmse"] and handoff["test_metrics"]["mae"]


def verify_pipeline(pipe: Pipeline, train: pd.DataFrame) -> None:
    assert isinstance(pipe, Pipeline)
    assert [name for name, _ in pipe.steps][:2] == ["features", "preprocess"]
    assert pipe.steps[-1][0] == "model"

    ft = pipe.steps[0][1]
    assert isinstance(ft, FunctionTransformer)
    assert ft.func is build_features
    assert ft.func.__name__ == "build_features"
    freq = restaurant_frequency_counts(train)
    assert ft.kw_args["freq_counts"] == freq
    # unseen restaurant id maps to zero
    sample = train.head(1).copy()
    sample.loc[sample.index[0], "restaurant_id"] = 999999999
    bf = build_features(sample, ft.kw_args["freq_counts"])
    assert float(bf["restaurant_freq"].iloc[0]) == 0.0

    pre = pipe.named_steps["preprocess"]
    assert hasattr(pre, "transformers_")  # fitted
    model = pipe.named_steps["model"]
    assert isinstance(model, Lasso)
    assert np.isclose(float(model.alpha), EXPECTED_ALPHA)
    # no refitting required: predict should work
    _ = pipe.predict(train.head(2))


def pick_five_rows(test: pd.DataFrame, pipe: Pipeline) -> pd.DataFrame:
    # deterministic: first 5 rows where required raw inputs are present
    needed = [
        "order_id", "restaurant_id", "city", "order_ts", "items", "order_value_inr",
        "distance_km", "prep_time_min", "rider_load", "weather", "payment_mode", "promo_used",
    ]
    candidates = test.dropna(subset=needed).head(5).copy()
    assert len(candidates) == 5
    # ensure pipeline accepts them raw
    pred = pipe.predict(candidates)
    assert len(pred) == 5
    return candidates


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    handoff = joblib.load(HANDOFF_PATH)
    verify_handoff(handoff, train)

    pipeline = handoff["fitted_pipeline_full_train"]
    verify_pipeline(pipeline, train)

    sample = pick_five_rows(test, pipeline)
    pred_before = np.asarray(pipeline.predict(sample), dtype=float)
    handoff_pred = np.asarray(handoff["test_predictions"], dtype=float)
    sample_idx = sample.index.to_numpy()
    pred_handoff = handoff_pred[sample_idx]
    assert np.allclose(pred_before, pred_handoff, rtol=0, atol=TOL)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    assert MODEL_PATH.exists()
    size_bytes = MODEL_PATH.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    file_hash = sha256_file(MODEL_PATH)
    assert size_bytes < MAX_BYTES

    loaded = joblib.load(MODEL_PATH)
    verify_pipeline(loaded, train)
    pred_after = np.asarray(loaded.predict(sample), dtype=float)
    assert np.isfinite(pred_after).all()
    max_diff = float(np.max(np.abs(pred_before - pred_after)))
    assert max_diff <= TOL

    # fresh-process load verification
    code = (
        "import sys,joblib,numpy as np,pandas as pd; "
        "from pathlib import Path; "
        "sys.path.insert(0,'src'); "
        "p=joblib.load(r'models/eta_pipeline.joblib'); "
        "t=pd.read_csv(r'data/test.csv'); "
        "ids=" + repr(sample['order_id'].astype(str).tolist()) + "; "
        "s=t[t['order_id'].astype(str).isin(ids)].copy(); "
        "s['order_id']=s['order_id'].astype(str); "
        "s=s.set_index('order_id').loc[ids].reset_index(); "
        "pred=p.predict(s); "
        "print('n=',len(pred),'finite=',np.isfinite(pred).all())"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    fresh_ok = proc.returncode == 0 and "n= 5 finite= True" in proc.stdout

    print("Task 8 final model artefact")
    print(f"model_path={MODEL_PATH}")
    print(f"size_bytes={size_bytes}")
    print(f"size_mb={size_mb:.6f}")
    print(f"sha256={file_hash}")
    print(f"under_25mb={size_bytes < MAX_BYTES}")
    print(f"max_abs_diff_before_after={max_diff}")
    print(f"fresh_process_ok={fresh_ok}")
    if not fresh_ok:
        print(proc.stdout)
        print(proc.stderr)
    print("five_row_verification")
    rows = []
    for i, (_, row) in enumerate(sample.iterrows()):
        rows.append({
            "order_id": str(row["order_id"]),
            "actual_delivery_time_min": float(row[TARGET]),
            "predicted_delivery_time_min": float(pred_after[i]),
            "handoff_prediction": float(pred_handoff[i]),
        })
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    assert fresh_ok


if __name__ == "__main__":
    main()

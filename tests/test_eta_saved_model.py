"""
Focused checks for Part B Stage 1 task 8 (final ETA model artefact).

Run with:
    .venv\\Scripts\\python.exe tests\\test_eta_saved_model.py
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from features import build_features, restaurant_frequency_counts  # noqa: E402

MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
HANDOFF_PATH = REPO_ROOT / "models" / "task6_eta_handoff.joblib"
TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
LOG_PATH = REPO_ROOT / "experiments" / "experiment_log.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_eta_model.md"
EXPECTED_ALPHA = 0.002154434690031882
EXPECTED_HASH = "cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0"
EXPECTED_DATA_VERSION = "4492ba5574bcfd0f8540cc34d732dcbd7dcfe8293f82bfdc4157df09671a36f7"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sample(test: pd.DataFrame) -> pd.DataFrame:
    needed = [
        "order_id", "restaurant_id", "city", "order_ts", "items", "order_value_inr",
        "distance_km", "prep_time_min", "rider_load", "weather", "payment_mode", "promo_used",
    ]
    return test.dropna(subset=needed).head(5).copy()


def test_artefact_exists_and_size() -> None:
    assert MODEL_PATH.exists()
    size = MODEL_PATH.stat().st_size
    assert size > 0
    assert size < 25 * 1024 * 1024
    assert sha256_file(MODEL_PATH) == EXPECTED_HASH


def test_loaded_pipeline_structure() -> None:
    pipe = joblib.load(MODEL_PATH)
    assert isinstance(pipe, Pipeline)
    assert [n for n, _ in pipe.steps] == ["features", "preprocess", "model"]
    ft = pipe.steps[0][1]
    assert isinstance(ft, FunctionTransformer)
    assert ft.func is build_features
    assert ft.kw_args.keys() == {"freq_counts"}
    model = pipe.named_steps["model"]
    assert isinstance(model, Lasso)
    assert np.isclose(float(model.alpha), EXPECTED_ALPHA)
    # fitted preprocessing
    assert hasattr(pipe.named_steps["preprocess"], "transformers_")


def test_frozen_freq_dict_and_unseen() -> None:
    pipe = joblib.load(MODEL_PATH)
    train = pd.read_csv(TRAIN_PATH)
    freq = restaurant_frequency_counts(train)
    assert pipe.steps[0][1].kw_args["freq_counts"] == freq
    sample = train.head(1).copy()
    sample.loc[sample.index[0], "restaurant_id"] = 999999999
    bf = build_features(sample, pipe.steps[0][1].kw_args["freq_counts"])
    assert float(bf["restaurant_freq"].iloc[0]) == 0.0


def test_prediction_and_serialization_consistency() -> None:
    pipe = joblib.load(MODEL_PATH)
    handoff = joblib.load(HANDOFF_PATH)
    test = pd.read_csv(TEST_PATH)
    sample = _sample(test)
    pred = np.asarray(pipe.predict(sample), dtype=float)
    assert pred.shape == (5,)
    assert np.isfinite(pred).all()
    handoff_pred = np.asarray(handoff["test_predictions"], dtype=float)[sample.index.to_numpy()]
    assert np.allclose(pred, handoff_pred, rtol=0, atol=1e-9)
    # reload again
    pipe2 = joblib.load(MODEL_PATH)
    pred2 = np.asarray(pipe2.predict(sample), dtype=float)
    assert np.max(np.abs(pred - pred2)) <= 1e-9


def test_fresh_process_load() -> None:
    test = pd.read_csv(TEST_PATH)
    sample = _sample(test)
    ids = sample["order_id"].astype(str).tolist()
    code = (
        "import sys,joblib,numpy as np,pandas as pd; "
        "sys.path.insert(0,'src'); "
        "p=joblib.load(r'models/eta_pipeline.joblib'); "
        "t=pd.read_csv(r'data/test.csv'); "
        f"ids={ids!r}; "
        "s=t[t['order_id'].astype(str).isin(ids)].copy(); s['order_id']=s['order_id'].astype(str); "
        "s=s.set_index('order_id').loc[ids].reset_index(); "
        "pred=p.predict(s); print(len(pred), np.isfinite(pred).all())"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "5 True" in proc.stdout


def test_report_contains_required_items() -> None:
    text = REPORT_PATH.read_text(encoding="utf-8")
    for item in [
        "## Task 8: final model artefact",
        "models/eta_pipeline.joblib",
        "joblib.dump(pipeline, output_path, compress=3)",
        "compress=3",
        EXPECTED_HASH,
        "under 25 MB",
        "Never load a joblib or pickle model file from an untrusted source, because deserialization can execute arbitrary code.",
        "100005",
        "fresh-process",
    ]:
        assert item.lower() in text.lower(), item


def test_original_data_and_log_unchanged() -> None:
    assert sha256_file(TRAIN_PATH) == EXPECTED_DATA_VERSION
    log = pd.read_csv(LOG_PATH)
    final = log[log["run_id"] == "FINAL"].iloc[0]
    assert final["model"] == "Lasso"
    assert (log["run_id"] == "FINAL").sum() == 1


def main() -> None:
    tests = [
        test_artefact_exists_and_size,
        test_loaded_pipeline_structure,
        test_frozen_freq_dict_and_unseen,
        test_prediction_and_serialization_consistency,
        test_fresh_process_load,
        test_report_contains_required_items,
        test_original_data_and_log_unchanged,
    ]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} Stage 1 task 8 artefact checks passed.")


if __name__ == "__main__":
    main()

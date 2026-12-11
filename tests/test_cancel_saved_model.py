import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from features import build_features, restaurant_frequency_counts  # noqa: E402

MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
TASK12_JSON = REPO_ROOT / "experiments" / "task12_cv_comparison.json"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
SAMPLE_IDS = ["100005", "100006", "100008", "100014", "100017"]


def _load():
    train = pd.read_csv(REPO_ROOT / "data" / "train.csv")
    test = pd.read_csv(REPO_ROOT / "data" / "test.csv")
    pipe = joblib.load(MODEL_PATH)
    th = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    return train, test, pipe, th


def test_saved_pipeline_structure_and_artifacts():
    train, _, pipe, th = _load()
    assert isinstance(pipe, Pipeline)
    assert [n for n, _ in pipe.steps] == ["features", "preprocess", "model"]
    ft = pipe.named_steps["features"]
    assert isinstance(ft, FunctionTransformer)
    assert ft.func is build_features
    assert ft.func.__name__ == "build_features"
    freq = restaurant_frequency_counts(train)
    assert ft.kw_args["freq_counts"] == freq
    assert len(freq) == 240 and sum(freq.values()) == 9568
    model = pipe.named_steps["model"]
    assert isinstance(model, LogisticRegression)
    assert model.class_weight is None
    assert model.classes_.tolist() == [0, 1]
    assert hasattr(pipe.named_steps["preprocess"], "transformers_")
    assert hasattr(model, "coef_")
    assert abs(float(th["threshold"]) - 0.09) < 1e-12
    assert th["model"] == "LogisticRegression() [A_logreg_default]"
    task12 = json.loads(TASK12_JSON.read_text(encoding="utf-8"))
    assert task12["winner"]["approach"] == "A_logreg_default"
    assert abs(float(task12["winner"]["mean_pr_auc"]) - 0.265118297854) < 1e-9
    assert MODEL_PATH.stat().st_size < 25 * 1024 * 1024


def test_reload_matches_and_fresh_process():
    _, test, pipe, th = _load()
    sample = test[test["order_id"].astype(str).isin(SAMPLE_IDS)].copy()
    sample["order_id"] = sample["order_id"].astype(str)
    sample = sample.set_index("order_id").loc[SAMPLE_IDS].reset_index()
    before = pipe.predict_proba(sample)[:, 1]
    reloaded = joblib.load(MODEL_PATH)
    after = reloaded.predict_proba(sample)[:, 1]
    assert np.allclose(before, after, rtol=0, atol=1e-9)
    assert np.array_equal((before >= th["threshold"]).astype(int), (after >= th["threshold"]).astype(int))
    code = (
        "import sys,joblib,numpy as np,pandas as pd; sys.path.insert(0,'src'); "
        f"p=joblib.load(r'{MODEL_PATH}'); t=pd.read_csv(r'data/test.csv'); ids={SAMPLE_IDS!r}; "
        "s=t[t['order_id'].astype(str).isin(ids)].copy(); s['order_id']=s['order_id'].astype(str); s=s.set_index('order_id').loc[ids].reset_index(); "
        "print(','.join(f'{x:.12f}' for x in p.predict_proba(s)[:,1]))"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    fresh = np.array([float(x) for x in proc.stdout.strip().split(",")])
    assert np.allclose(before, fresh, rtol=0, atol=1e-9)


def test_reproduced_test_metrics_and_thresholds():
    _, test, pipe, _ = _load()
    X = test.drop(columns=["cancelled"])
    y = test["cancelled"].astype(int).to_numpy()
    probs = pipe.predict_proba(X)[:, 1]
    assert abs(float(average_precision_score(y, probs)) - 0.32952520472) < 1e-6
    for thr, exp in {
        0.5: (2227, 8, 144, 13, 17400.0),
        0.09: (1842, 393, 60, 97, 13095.0),
    }.items():
        pred = (probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        total = 120 * fn + 15 * fp
        assert (tn, fp, fn, tp, float(total)) == exp


def test_stage3_preprocessing_handoff():
    train, test, pipe, _ = _load()
    prep = Pipeline(pipe.steps[:-1])
    Xt_train = prep.transform(train.drop(columns=["cancelled"]))
    Xt_test = prep.transform(test.drop(columns=["cancelled"]))
    Xt_train = np.asarray(Xt_train.toarray() if hasattr(Xt_train, "toarray") else Xt_train, dtype=float)
    Xt_test = np.asarray(Xt_test.toarray() if hasattr(Xt_test, "toarray") else Xt_test, dtype=float)
    names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    assert Xt_train.shape == (9568, 32)
    assert Xt_test.shape == (2392, 32)
    assert len(names) == 32
    assert np.isfinite(Xt_train).all() and np.isfinite(Xt_test).all()
    joined = " ".join(names)
    for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id"]:
        assert bad not in joined


def test_report_contains_task16_and_doc_fixes():
    text = REPORT_PATH.read_text(encoding="utf-8")
    for needle in [
        "## Task 16 - Final classifier artefact",
        "models/cancel_pipeline.joblib",
        "Never load a joblib or pickle model file from an untrusted source, because deserialization can execute arbitrary code.",
        "cancel_probability = pipeline.predict_proba(raw_orders)[:, positive_class_index]",
        "flag = (cancel_probability >= 0.09).astype(int)",
        "Stage 3 preprocessing handoff",
        "Mean abs(SHAP)",
        "original value missing; transformed feature value shown",
    ]:
        assert needle in text
    assert "avg_prep_min=30.900 (lowered the XGBoost log-odds margin); rider_load=0.000 (lowered the XGBoost log-odds margin)." not in text
    assert text.count("## Task 16 - Final classifier artefact") == 1

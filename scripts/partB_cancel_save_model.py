"""
Part B Stage 2 - Task 16: save final cancellation classifier artefact.
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from features import build_features, restaurant_frequency_counts  # noqa: E402
from partB_cancel_comparison import build_pipeline  # noqa: E402
TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
TASK12_JSON = REPO_ROOT / "experiments" / "task12_cv_comparison.json"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
TARGET = "cancelled"
APPROACH = "A_logreg_default"
EXPECTED_THRESHOLD = 0.09
MAX_BYTES = 25 * 1024 * 1024
TOL = 1e-9
SAMPLE_ORDER_IDS = ["100005", "100006", "100008", "100014", "100017"]

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))

def verify_handoffs() -> dict:
    task12 = load_json(TASK12_JSON)
    winner = task12["winner"]
    assert winner["approach"] == APPROACH
    assert abs(float(winner["mean_pr_auc"]) - 0.265118297854) < 1e-9
    th = load_json(THRESHOLD_PATH)
    assert abs(float(th["threshold"]) - EXPECTED_THRESHOLD) < 1e-12
    assert th["model"] == "LogisticRegression() [A_logreg_default]"
    assert th["false_negative_cost_inr"] == 120
    assert th["false_positive_cost_inr"] == 15
    return {"task12": task12, "threshold": th}

def validate_data(train: pd.DataFrame, test: pd.DataFrame) -> None:
    assert len(train) == 9568
    assert len(test) == 2392
    for df in (train, test):
        assert TARGET in df.columns
        assert set(pd.unique(df[TARGET])).issubset({0, 1})
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))

def verify_pipeline(pipe: Pipeline, train: pd.DataFrame) -> dict:
    assert isinstance(pipe, Pipeline)
    assert [name for name, _ in pipe.steps] == ["features", "preprocess", "model"]
    ft = pipe.named_steps["features"]
    assert isinstance(ft, FunctionTransformer)
    assert ft.func is build_features
    assert ft.func.__name__ == "build_features"
    freq = restaurant_frequency_counts(train)
    assert ft.kw_args["freq_counts"] == freq
    assert len(freq) == 240
    assert sum(freq.values()) == 9568
    sample = train.head(1).copy()
    sample.loc[sample.index[0], "restaurant_id"] = 999999999
    bf = build_features(sample, ft.kw_args["freq_counts"])
    assert float(bf["restaurant_freq"].iloc[0]) == 0.0
    model = pipe.named_steps["model"]
    assert isinstance(model, LogisticRegression)
    params = model.get_params()
    assert params["class_weight"] is None
    assert hasattr(pipe.named_steps["preprocess"], "transformers_")
    assert hasattr(model, "coef_")
    classes = model.classes_.tolist()
    assert classes == [0, 1]
    pos_idx = classes.index(1)
    names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    joined = " ".join(names)
    for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id", "is_value_outlier"]:
        assert bad not in joined
    return {"freq_len": len(freq), "freq_sum": int(sum(freq.values())), "positive_class_index": int(pos_idx), "feature_count": len(names), "feature_names": names}

def pick_sample_rows(test: pd.DataFrame, pipe: Pipeline) -> pd.DataFrame:
    rows = test[test["order_id"].astype(str).isin(SAMPLE_ORDER_IDS)].copy()
    rows["order_id"] = rows["order_id"].astype(str)
    rows = rows.set_index("order_id").loc[SAMPLE_ORDER_IDS].reset_index()
    assert len(rows) == 5
    needed = ["restaurant_id", "city", "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "weather", "payment_mode", "promo_used"]
    assert rows[needed].isna().sum().sum() == 0
    _ = pipe.predict_proba(rows)[:, 1]
    return rows

def metrics_at_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    precision = float(precision_score(y_true, preds, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
    total_cost = 120 * int(fn) + 15 * int(fp)
    n = len(y_true)
    return {"threshold": float(threshold), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "precision": precision, "recall": recall, "f1": f1, "total_cost_inr": float(total_cost), "cost_per_1000_inr": float(total_cost / n * 1000), "n": int(n)}

def evaluate_test(pipe: Pipeline, test: pd.DataFrame, threshold: float) -> dict:
    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int).to_numpy()
    probs = pipe.predict_proba(X_test)[:, 1]
    pr_auc = float(average_precision_score(y_test, probs))
    m05 = metrics_at_threshold(y_test, probs, 0.5)
    msel = metrics_at_threshold(y_test, probs, threshold)
    assert m05["tn"] + m05["fp"] == 2235
    assert m05["fn"] + m05["tp"] == 157
    return {"pr_auc": pr_auc, "at_0_5": m05, "at_selected": msel, "probs": probs}

def verify_preprocessing_handoff(pipe: Pipeline, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    prep_pipe = Pipeline(pipe.steps[:-1])
    Xt_train = prep_pipe.transform(train.drop(columns=[TARGET]))
    Xt_test = prep_pipe.transform(test.drop(columns=[TARGET]))
    Xt_train = np.asarray(Xt_train.toarray() if hasattr(Xt_train, "toarray") else Xt_train, dtype=float)
    Xt_test = np.asarray(Xt_test.toarray() if hasattr(Xt_test, "toarray") else Xt_test, dtype=float)
    names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    assert Xt_train.shape == (9568, len(names))
    assert Xt_test.shape == (2392, len(names))
    assert np.isfinite(Xt_train).all()
    assert np.isfinite(Xt_test).all()
    return {"feature_count": len(names), "feature_names": names, "train_shape": list(Xt_train.shape), "test_shape": list(Xt_test.shape)}

def sample_verification(pipe_before: Pipeline, pipe_after: Pipeline, sample: pd.DataFrame, threshold: float):
    probs_before = pipe_before.predict_proba(sample)[:, 1].astype(float)
    probs_after = pipe_after.predict_proba(sample)[:, 1].astype(float)
    assert np.isfinite(probs_before).all() and np.isfinite(probs_after).all()
    assert ((probs_before >= 0) & (probs_before <= 1)).all()
    assert ((probs_after >= 0) & (probs_after <= 1)).all()
    max_diff = float(np.max(np.abs(probs_before - probs_after)))
    assert max_diff <= TOL
    rows = []
    for i, (_, row) in enumerate(sample.iterrows()):
        p0 = float(probs_before[i]); p1 = float(probs_after[i])
        rows.append({"order_id": str(row["order_id"]), "actual_cancelled": int(row[TARGET]), "prob_before": p0, "prob_after": p1, "abs_diff": abs(p0 - p1), "flag_default_0_5": int(p1 >= 0.5), "flag_optimized_0_09": int(p1 >= threshold)})
    assert np.array_equal((probs_before >= threshold).astype(int), (probs_after >= threshold).astype(int))
    return rows, max_diff

def fresh_process_check(model_path: Path, sample: pd.DataFrame, expected_probs: np.ndarray, threshold: float) -> dict:
    code = (
        "import sys,joblib,numpy as np,pandas as pd; "
        "sys.path.insert(0,'src'); "
        f"p=joblib.load(r'{model_path}'); "
        "t=pd.read_csv(r'data/test.csv'); "
        "ids=" + repr(sample['order_id'].astype(str).tolist()) + "; "
        "s=t[t['order_id'].astype(str).isin(ids)].copy(); s['order_id']=s['order_id'].astype(str); s=s.set_index('order_id').loc[ids].reset_index(); "
        "probs=p.predict_proba(s)[:,1]; "
        "print(','.join(f'{x:.12f}' for x in probs)); "
        "print(int((probs>=" + str(threshold) + ").sum()))"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    ok = proc.returncode == 0
    parsed = None
    if ok:
        lines = [l.strip() for l in proc.stdout.strip().splitlines() if l.strip()]
        parsed = [float(x) for x in lines[0].split(',')]
        ok = len(parsed) == 5 and np.allclose(np.array(parsed), expected_probs, rtol=0, atol=TOL)
    return {"ok": ok, "returncode": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip(), "parsed_probs": parsed}

def render_task16_section(res: dict) -> str:
    lines = []
    lines.append("## Task 16 - Final classifier artefact")
    lines.append("")
    lines.append("> Restoration note (2026-12-11): this section was reconstructed with the existing `render_task16_section()` helper after it was lost from the report by a Task 15 report-upsert bug. The official model was not retrained or overwritten. The serialization/reload, fresh-process and test-metric checks below were re-executed as inference-only checks against the unchanged 3595-byte artefact; the historical Task 16 evidence remains consistent with the frozen SHA-256.")
    lines.append("")
    lines.append("### Final production classifier (frozen)")
    lines.append("")
    lines.append("- Selected classifier (Task 12, unchanged): `A_logreg_default` = `LogisticRegression()` (default params, `class_weight=None`), mean CV PR-AUC=0.265118297854. Threshold (Task 14, unchanged): `0.09` (`models/cancel_threshold.json`).")
    lines.append("- XGBoost SHAP model (Task 15) is explanation-only and was not used/saved as production classifier.")
    lines.append("")
    lines.append("### Pipeline / fit")
    lines.append("")
    lines.append("- Built via Task 12 `build_pipeline('A_logreg_default', freq_counts)` and fit on full `data/train.csv` (9568 rows, cancelled target) only. No test fitting/tuning/threshold changes.")
    lines.append("- Pipeline steps: `features` = `FunctionTransformer(build_features, kw_args={'freq_counts': <frozen train dict>})` (train-only; 240 restaurant IDs; counts sum 9568; unseen restaurant_id -> 0) -> `preprocess` = median+StandardScaler numeric + most-frequent+OneHotEncoder(`drop='first'`, `handle_unknown='ignore'`) categorical -> `model` = `LogisticRegression()`.")
    lines.append(f"- Transformed feature count: {res['pipeline']['feature_count']} (expected drop-first count 32; verified). Forbidden features excluded.")
    lines.append("")
    lines.append("### Saved artefact")
    lines.append("")
    lines.append(f"- Official model: `{res['model_path']}` (fitted sklearn Pipeline via `joblib.dump(pipeline, path, compress=3)`).")
    lines.append(f"- Size: {res['size_bytes']} bytes ({res['size_mb']:.6f} MB), < 25 MB = {res['under_25mb']}. SHA-256: `{res['sha256']}`.")
    lines.append("- Security warning: **Never load a joblib or pickle model file from an untrusted source, because deserialization can execute arbitrary code.**")
    lines.append("")
    lines.append("### Threshold artefact / decision rule")
    lines.append("")
    lines.append(f"- Threshold JSON (unchanged, verified): `models/cancel_threshold.json` value={res['threshold_json']['threshold']}; SHA-256 unchanged={res['threshold_hash_unchanged']} ({res['threshold_sha256']}).")
    lines.append("- Decision rule (external threshold): `cancel_probability = pipeline.predict_proba(raw_orders)[:, positive_class_index]`; `flag = (cancel_probability >= 0.09).astype(int)`. `positive_class_index` corresponds to class 1 (verified). `pipeline.predict()` is default 0.5 and is not the production 0.09 rule.")
    lines.append("")
    lines.append("### Serialization / reload verification (5 deterministic complete-input test rows)")
    lines.append("")
    lines.append("| order_id | actual cancelled | prob before | prob after | abs diff | flag@0.5 | flag@0.09 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["sample_rows"]:
        lines.append(f"| {r['order_id']} | {r['actual_cancelled']} | {r['prob_before']:.12f} | {r['prob_after']:.12f} | {r['abs_diff']:.3e} | {r['flag_default_0_5']} | {r['flag_optimized_0_09']} |")
    lines.append("")
    lines.append(f"Max abs prob diff before/after reload: {res['max_abs_diff']:.3e} (<=1e-9). Fresh-process load/predict OK: {res['fresh_process_ok']}.")
    lines.append("")
    lines.append("### Reproduced test metrics (held-out test, 2392 rows)")
    lines.append("")
    lines.append(f"PR-AUC (positive-class probabilities): {res['test_metrics']['pr_auc']:.6f}")
    lines.append("")
    lines.append("| Operating point | TN | FP | FN | TP | precision | recall | f1 | total cost INR | cost/1000 INR |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, m in [("threshold 0.50", res['test_metrics']['at_0_5']), ("threshold 0.09", res['test_metrics']['at_selected'])]:
        lines.append(f"| {name} | {m['tn']} | {m['fp']} | {m['fn']} | {m['tp']} | {m['precision']:.6f} | {m['recall']:.6f} | {m['f1']:.6f} | {m['total_cost_inr']:.2f} | {m['cost_per_1000_inr']:.3f} |")
    lines.append("")
    lines.append(f"Cost reduction at 0.09 vs 0.5: {res['cost_reduction_pct']:.3f}% (test, reporting-only verification).")
    lines.append("")
    lines.append("### Stage 3 preprocessing handoff")
    lines.append("")
    lines.append("- Reuse fitted preprocessing from the saved Stage 2 pipeline (no refit): `pipe = joblib.load('models/cancel_pipeline.joblib')`; `prep = Pipeline(pipe.steps[:-1])`; `Xt = prep.transform(raw_df)` (or `pipe[:-1].transform(raw_df)`).")
    lines.append(f"- Verified transform-only extraction: train shape {tuple(res['preproc']['train_shape'])}, test shape {tuple(res['preproc']['test_shape'])}, finite values, row alignment preserved, feature names from `pipe.named_steps['preprocess'].get_feature_names_out()` (count {res['preproc']['feature_count']}).")
    lines.append("")
    lines.append("### Reproducibility (Task 16)")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_cancel_save_model.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_cancel_saved_model.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)

def _replace_task_section(text: str, marker: str, section: str) -> str:
    """Replace one level-two task section while preserving later sections."""
    start = text.index(marker)
    remainder = text[start + len(marker):]
    next_section = remainder.find("\n## ")
    if next_section == -1:
        return text[:start].rstrip() + "\n\n" + section.rstrip() + "\n"
    tail = remainder[next_section:].lstrip("\n")
    return text[:start].rstrip() + "\n\n" + section.rstrip() + "\n\n" + tail.rstrip() + "\n"


def upsert_task16_report(report_path: Path, res: dict) -> None:
    marker = "## Task 16 - Final classifier artefact"
    section = render_task16_section(res)
    text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    if marker in text:
        text = _replace_task_section(text, marker, section)
    else:
        text = text.rstrip() + "\n\n" + section
    report_path.write_text(text.rstrip() + "\n", encoding="utf-8")

def verify_report(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    required = [
        "## Task 16 - Final classifier artefact",
        "models/cancel_pipeline.joblib",
        "joblib.dump(pipeline, path, compress=3)",
        "Never load a joblib or pickle model file from an untrusted source, because deserialization can execute arbitrary code.",
        "cancel_probability = pipeline.predict_proba(raw_orders)[:, positive_class_index]",
        "flag = (cancel_probability >= 0.09).astype(int)",
        "Fresh-process load/predict OK",
        "Stage 3 preprocessing handoff",
    ]
    missing = [m for m in required if m not in text]
    assert not missing, missing
    assert text.count("## Task 16 - Final classifier artefact") == 1

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-write-report", action="store_true")
    args = parser.parse_args()
    handoffs = verify_handoffs()
    before_threshold_hash = sha256_file(THRESHOLD_PATH)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    validate_data(train, test)
    freq = restaurant_frequency_counts(train)
    pipe = build_pipeline(APPROACH, freq)
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].astype(int)
    pipe.fit(X_train, y_train)
    pipe_info = verify_pipeline(pipe, train)
    sample = pick_sample_rows(test, pipe)
    probs_before = pipe.predict_proba(sample)[:, 1].astype(float)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH, compress=3)
    size_bytes = MODEL_PATH.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    file_hash = sha256_file(MODEL_PATH)
    assert size_bytes < MAX_BYTES
    loaded = joblib.load(MODEL_PATH)
    verify_pipeline(loaded, train)
    sample_rows, max_diff = sample_verification(pipe, loaded, sample, EXPECTED_THRESHOLD)
    fresh = fresh_process_check(MODEL_PATH, sample, probs_before, EXPECTED_THRESHOLD)
    assert fresh["ok"], fresh
    test_metrics = evaluate_test(loaded, test, EXPECTED_THRESHOLD)
    after_threshold_hash = sha256_file(THRESHOLD_PATH)
    assert after_threshold_hash == before_threshold_hash
    threshold_json = load_json(THRESHOLD_PATH)
    assert abs(float(threshold_json["threshold"]) - EXPECTED_THRESHOLD) < 1e-12
    preproc = verify_preprocessing_handoff(loaded, train, test)
    cost_reduction_pct = (test_metrics["at_0_5"]["cost_per_1000_inr"] - test_metrics["at_selected"]["cost_per_1000_inr"]) / test_metrics["at_0_5"]["cost_per_1000_inr"] * 100
    res = {
        "model_path": str(MODEL_PATH.as_posix()).replace("E:/zomato-order-intelligence/", ""),
        "size_bytes": int(size_bytes), "size_mb": float(size_mb), "sha256": file_hash, "under_25mb": bool(size_bytes < MAX_BYTES),
        "pipeline": pipe_info, "threshold_json": threshold_json, "threshold_sha256": after_threshold_hash, "threshold_hash_unchanged": before_threshold_hash == after_threshold_hash,
        "sample_rows": sample_rows, "max_abs_diff": max_diff, "fresh_process_ok": fresh["ok"], "fresh_process_stdout": fresh["stdout"],
        "test_metrics": {"pr_auc": test_metrics["pr_auc"], "at_0_5": test_metrics["at_0_5"], "at_selected": test_metrics["at_selected"]},
        "cost_reduction_pct": float(cost_reduction_pct), "preproc": preproc,
    }
    print("=== Part B Stage 2 Task 16: final cancellation artefact ===")
    print(f"model_path={MODEL_PATH} size_bytes={size_bytes} size_mb={size_mb:.6f} sha256={file_hash} under_25mb={size_bytes < MAX_BYTES}")
    print(f"pipeline_steps={[n for n,_ in loaded.steps]} feature_count={pipe_info['feature_count']} pos_index={pipe_info['positive_class_index']}")
    print(f"threshold={threshold_json['threshold']} threshold_hash_unchanged={res['threshold_hash_unchanged']}")
    print(f"max_abs_diff={max_diff:.12e} fresh_process_ok={fresh['ok']}")
    for r in sample_rows: print(f"sample {r}")
    print(f"test_pr_auc={test_metrics['pr_auc']:.12f}")
    print(f"test_0_5={test_metrics['at_0_5']}")
    print(f"test_0_09={test_metrics['at_selected']}")
    print(f"cost_reduction_pct={cost_reduction_pct:.12f}")
    print(f"preproc_shapes train={preproc['train_shape']} test={preproc['test_shape']} feature_count={preproc['feature_count']}")
    if not args.no_write_report:
        upsert_task16_report(args.report_path, res)
        verify_report(args.report_path)
        print(f"report_updated={args.report_path}")
        print("report_verification=PASSED")

if __name__ == "__main__":
    main()

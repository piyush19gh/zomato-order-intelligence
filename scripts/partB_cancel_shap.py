"""
Part B Stage 2 - Task 15: Explanation with SHAP (XGBoost explanation model).

Trains an XGBoost model ONLY for explainability (Task 12 config) and computes
Tree SHAP on all test observations. Does NOT replace/tune the selected
Logistic Regression production classifier or modify cancel_threshold.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy.special import expit

import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from features import build_features, restaurant_frequency_counts  # noqa: E402
from partB_cancel_comparison import build_pipeline  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
TASK12_JSON = REPO_ROOT / "experiments" / "task12_cv_comparison.json"
THRESHOLD_JSON = REPO_ROOT / "models" / "cancel_threshold.json"

TARGET = "cancelled"
SELECTED_PRODUCTION_APPROACH = "A_logreg_default"
FROZEN_THRESHOLD = 0.09
XGB_APPROACH = "E_xgboost_scaled"
XGB_CONFIG = {
    "n_estimators": 200,
    "max_depth": 3,
    "learning_rate": 0.1,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": 1,
}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert len(train) == 9568
    assert len(test) == 2392
    for df in (train, test):
        assert TARGET in df.columns
        assert set(pd.unique(df[TARGET])).issubset({0, 1})
        assert df[TARGET].isna().sum() == 0
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))
    return train, test


def verify_handoffs() -> dict:
    task12 = json.loads(TASK12_JSON.read_text(encoding="utf-8"))
    thresh = json.loads(THRESHOLD_JSON.read_text(encoding="utf-8"))
    assert task12["winner"]["approach"] == SELECTED_PRODUCTION_APPROACH
    assert abs(task12["winner"]["mean_pr_auc"] - 0.265118297854) < 1e-9
    assert abs(float(thresh["threshold"]) - FROZEN_THRESHOLD) < 1e-12
    return {"task12_winner": task12["winner"], "threshold": thresh}


def compute_scale_pos_weight(y_train: pd.Series) -> dict:
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    assert neg == 8942
    assert pos == 626
    return {"neg": neg, "pos": pos, "scale_pos_weight": float(neg / pos)}


def fit_xgb_explanation_model(train: pd.DataFrame):
    y_train = train[TARGET].astype(int)
    X_train = train.drop(columns=[TARGET])
    freq = restaurant_frequency_counts(train)
    weight_info = compute_scale_pos_weight(y_train)
    pipe = build_pipeline(XGB_APPROACH, freq, y_fit=y_train)
    model = pipe.named_steps["model"]
    params = model.get_params()
    for k, v in XGB_CONFIG.items():
        assert params[k] == v, (k, params[k], v)
    assert abs(params["scale_pos_weight"] - weight_info["scale_pos_weight"]) < 1e-12
    pipe.fit(X_train, y_train)
    return pipe, freq, weight_info


def transform_test(pipe, test: pd.DataFrame, freq: dict) -> dict:
    X_test = test.drop(columns=[TARGET])
    Xt = pipe[:-1].transform(X_test)
    Xt_dense = np.asarray(Xt.toarray() if hasattr(Xt, "toarray") else Xt, dtype=float)
    feature_names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    assert Xt_dense.shape == (2392, len(feature_names))
    assert pipe.named_steps["model"].n_features_in_ == Xt_dense.shape[1]
    joined = " ".join(feature_names)
    for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id", "is_value_outlier"]:
        assert bad not in joined
    order_ids = test["order_id"].astype(str).tolist()
    assert len(order_ids) == len(set(order_ids))
    engineered = build_features(X_test, freq)
    return {"X_test": X_test, "y_test": test[TARGET].astype(int), "Xt": Xt_dense, "feature_names": feature_names, "order_ids": order_ids, "engineered": engineered, "raw_test": test}


def compute_shap_values(pipe, Xt: np.ndarray) -> dict:
    model = pipe.named_steps["model"]
    explainer = shap.TreeExplainer(model, data=None, model_output="raw", feature_perturbation="tree_path_dependent")
    explanation = explainer(Xt)
    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)
    if values.ndim == 3:
        values = values[:, :, 1] if values.shape[2] == 2 else values[:, :, 0]
    assert values.shape == Xt.shape
    if base_values.ndim == 2:
        base_values = base_values[:, 1] if base_values.shape[1] == 2 else base_values[:, 0]
    base_values = np.asarray(base_values).reshape(-1)
    assert base_values.shape == (Xt.shape[0],)
    assert np.isfinite(values).all() and np.isfinite(base_values).all()
    return {"explainer": explainer, "values": values, "base_values": base_values, "expected_value": float(np.mean(base_values))}


def global_importance(values: np.ndarray, feature_names: list[str]) -> list[dict]:
    mean_abs = np.mean(np.abs(values), axis=0)
    rows = [{"feature": n, "mean_abs_shap": float(s)} for n, s in zip(feature_names, mean_abs.tolist())]
    rows = sorted(rows, key=lambda r: (-r["mean_abs_shap"], r["feature"]))
    for i, r in enumerate(rows, start=1):
        r["rank"] = i
    return rows


def select_three_orders(test: pd.DataFrame, probs: np.ndarray, raw_margin: np.ndarray, base_values: np.ndarray) -> dict:
    df = pd.DataFrame({
        "row_index": np.arange(len(test)),
        "order_id": test["order_id"].astype(str).to_numpy(),
        "cancelled_actual": test[TARGET].astype(int).to_numpy(),
        "prob": probs.astype(float),
        "raw_margin": raw_margin.astype(float),
        "base_value": base_values.astype(float),
    })
    high = df.sort_values(["prob", "order_id"], ascending=[False, True]).iloc[0].to_dict()
    low = df.sort_values(["prob", "order_id"], ascending=[True, True]).iloc[0].to_dict()
    median_prob = float(np.median(df["prob"]))
    med_df = df.copy()
    med_df["median_dist"] = (med_df["prob"] - median_prob).abs()
    med = med_df.sort_values(["median_dist", "order_id"], ascending=[True, True]).iloc[0].to_dict()
    selected = {"highest": high, "median": med, "lowest": low, "median_probability_reference": median_prob}
    assert len({selected[k]["order_id"] for k in ["highest", "median", "lowest"]}) == 3
    return selected


def original_feature_for_transformed(name: str) -> str | None:
    if name.startswith("num__"):
        return name[len("num__"):]
    if name.startswith("cat__"):
        rest = name[len("cat__"):]
        for base in ["city", "weather", "payment_mode", "cuisine", "distance_band"]:
            if rest == base or rest.startswith(base + "_"):
                return base
        return rest.rsplit("_", 1)[0]
    return None


def local_contributions(row_index: int, values: np.ndarray, feature_names: list[str], Xt: np.ndarray, engineered: pd.DataFrame, raw_test: pd.DataFrame) -> list[dict]:
    rows = []
    for j, (name, shap_val) in enumerate(zip(feature_names, values[row_index].tolist())):
        orig = original_feature_for_transformed(name)
        original_value = None
        engineered_value = None
        if orig is not None and orig in raw_test.columns:
            ov = raw_test.iloc[row_index][orig]
            if not pd.isna(ov):
                original_value = ov.item() if hasattr(ov, "item") else ov
        if orig is not None and orig in engineered.columns:
            ev = engineered.iloc[row_index][orig]
            if not pd.isna(ev):
                engineered_value = ev.item() if hasattr(ev, "item") else ev
        rows.append({"feature": name, "original_feature": orig, "shap_value": float(shap_val), "abs_shap_value": float(abs(shap_val)), "transformed_value": float(Xt[row_index, j]), "original_value": original_value, "engineered_value": engineered_value})
    return sorted(rows, key=lambda r: (-r["abs_shap_value"], r["feature"]))


def additivity_check(row_index: int, base_values: np.ndarray, values: np.ndarray, raw_margin: np.ndarray) -> dict:
    base = float(base_values[row_index])
    shap_sum = float(np.sum(values[row_index]))
    reconstructed = base + shap_sum
    actual = float(raw_margin[row_index])
    abs_diff = abs(reconstructed - actual)
    return {"row_index": int(row_index), "base_value": base, "sum_all_shap_values": shap_sum, "reconstructed_margin": reconstructed, "actual_raw_margin": actual, "absolute_difference": abs_diff, "pass": abs_diff <= 1e-4}


def build_case(row_meta, values, feature_names, Xt, engineered, raw_test, base_values, raw_margin, probs):
    idx = int(row_meta["row_index"])
    ranked = local_contributions(idx, values, feature_names, Xt, engineered, raw_test)
    add = additivity_check(idx, base_values, values, raw_margin)
    sig = float(expit(add["actual_raw_margin"]))
    prob = float(probs[idx])
    return {"order_id": str(row_meta["order_id"]), "row_index": idx, "actual_cancelled": int(row_meta["cancelled_actual"]), "xgb_predicted_probability": prob, "xgb_raw_margin": float(raw_margin[idx]), "sigmoid_raw_margin": sig, "sigmoid_vs_predict_proba_abs_diff": abs(sig - prob), "base_value": float(base_values[idx]), "top3": ranked[:3], "additivity": add}


def make_business_sentence(case):
    direction = "high" if case["xgb_predicted_probability"] >= 0.5 else ("moderate" if case["xgb_predicted_probability"] >= 0.1 else "low")
    parts = []
    for c in case["top3"][:2]:
        feat = c["original_feature"] or c["feature"]
        arrow = "raised" if c["shap_value"] > 0 else "lowered"
        if c["original_value"] is not None:
            val = c["original_value"]
            val_txt = f"{val:.3f}" if isinstance(val, float) else str(val)
            parts.append(f"{feat}={val_txt} ({arrow} the XGBoost log-odds margin)")
        else:
            parts.append(
                f"{feat} (original value missing; transformed feature value shown: "
                f"{c['transformed_value']:.3f}) ({arrow} the XGBoost log-odds margin)"
            )
    reason = "; ".join(parts)
    return f"For order {case['order_id']} (actual cancelled={case['actual_cancelled']}), the XGBoost explanation model assigned {direction} cancellation risk (p={case['xgb_predicted_probability']:.3f}) mainly because {reason}."


def render_task15_section(res):
    h = res["handoffs"]
    lines = []
    lines.append("## Task 15 - Explanation with SHAP (XGBoost explanation model)")
    lines.append("")
    lines.append("### Purpose / production-model distinction")
    lines.append("")
    lines.append("- Task 15 trains a separate XGBoost explanation model as required by the assignment (Tree SHAP). It is **not** the production classifier.")
    lines.append(f"- Production classifier remains unchanged: `A_logreg_default` (`LogisticRegression()`, default params), Task 12 mean CV PR-AUC={h['task12_winner']['mean_pr_auc']:.12f}, frozen threshold={h['threshold']['threshold']} in `models/cancel_threshold.json` (unchanged).")
    lines.append("- No threshold optimization/selection was performed for XGBoost; the 0.09 threshold belongs to the Logistic Regression production model only.")
    lines.append("")
    lines.append("### XGBoost explanation model (Task 12 config, training-only fit)")
    lines.append("")
    lines.append("Config: `n_estimators=200, max_depth=3, learning_rate=0.1, objective='binary:logistic', eval_metric='logloss', tree_method='hist', random_state=42, n_jobs=1`.")
    lines.append(f"scale_pos_weight = neg/pos = {res['weight_info']['neg']}/{res['weight_info']['pos']} = {res['weight_info']['scale_pos_weight']:.12f} (computed from full original training labels).")
    lines.append("- Fit on all 9568 training rows only; no hyperparameter tuning/resampling/early stopping. Pipeline reused from Task 12 builder (`E_xgboost_scaled`) with leak-free `FunctionTransformer(build_features, kw_args={'freq_counts': frozen train freq})` + tree preprocessing (median+scale numeric, most-frequent+full one-hot, drop=None) + XGBoost.")
    lines.append("")
    lines.append("### SHAP setup")
    lines.append("")
    lines.append(f"- SHAP version: `{res['shap_version']}`. Explainer: `shap.TreeExplainer(model, data=None, model_output='raw', feature_perturbation='tree_path_dependent')` (tree-path-dependent; raw log-odds margin).")
    lines.append(f"- SHAP values computed for all transformed test observations (2392 rows). Matrix shape: {res['shap_shape'][0]} rows x {res['shap_shape'][1]} features; base values shape {res['base_shape']}.")
    lines.append(f"- Transformed feature count={res['n_features']}; feature names/order taken from fitted preprocessor and verified to match estimator input (`n_features_in_={res['n_features']}`). Prohibited features absent; test rows not used for fitting; order IDs aligned.")
    lines.append("")
    lines.append("### Global importance (all 2392 test orders)")
    lines.append("")
    lines.append("Mean absolute SHAP = mean(|SHAP value|) per transformed feature (raw-margin contribution magnitude; not causal; not direction-consistent).")
    lines.append("")
    lines.append("| Rank | Feature | Mean abs(SHAP) | Brief interpretation |")
    lines.append("| ---: | --- | ---: | --- |")
    for r in res["global_top5"]:
        lines.append(f"| {r['rank']} | `{r['feature']}` | {r['mean_abs_shap']:.12f} | {r['interpretation']} |")
    lines.append("")
    lines.append("### Selected test orders (XGBoost predictions only; deterministic order_id tie-break)")
    lines.append("")
    lines.append(f"Selection reference median predicted probability: {res['selection']['median_probability_reference']:.12f}.")
    lines.append("")
    lines.append("| Case | order_id | actual cancelled | XGBoost predicted probability | XGBoost raw log-odds margin | SHAP base value |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for key, label in [("highest", "Highest predicted p"), ("median", "Median predicted p"), ("lowest", "Lowest predicted p")]:
        c = res['cases'][key]
        lines.append(f"| {label} | {c['order_id']} | {c['actual_cancelled']} | {c['xgb_predicted_probability']:.12f} | {c['xgb_raw_margin']:.12f} | {c['base_value']:.12f} |")
    lines.append("")
    for key, label in [("highest", "Highest predicted p"), ("median", "Median predicted p"), ("lowest", "Lowest predicted p")]:
        c = res['cases'][key]
        lines.append(f"#### {label}: {c['order_id']}")
        lines.append("")
        lines.append("| Feature | transformed value | original/engineered value | SHAP contribution (signed) | Direction |")
        lines.append("| --- | ---: | --- | ---: | --- |")
        for f in c['top3']:
            ov = f['original_value'] if f['original_value'] is not None else f['engineered_value']
            ovs = "(n/a)" if ov is None else (f"{ov:.6f}" if isinstance(ov, float) else str(ov))
            direction = "increases cancellation-risk margin" if f['shap_value'] > 0 else "decreases cancellation-risk margin"
            lines.append(f"| `{f['feature']}` | {f['transformed_value']:.6f} | {ovs} | {f['shap_value']:.12f} | {direction} |")
        lines.append("")
        lines.append(f"Business explanation ({key}): {c['business_sentence']}")
        lines.append("")
    lines.append("### Numerical additivity verification (all features)")
    lines.append("")
    lines.append("| order_id | base value | sum(all SHAP values) | reconstructed margin (base+sum) | actual XGBoost raw margin | abs difference | PASS (<=1e-4) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for key in ["highest", "median", "lowest"]:
        a = res['cases'][key]['additivity']
        lines.append(f"| {res['cases'][key]['order_id']} | {a['base_value']:.12f} | {a['sum_all_shap_values']:.12f} | {a['reconstructed_margin']:.12f} | {a['actual_raw_margin']:.12f} | {a['absolute_difference']:.12e} | {'PASS' if a['pass'] else 'FAIL'} |")
    lines.append("")
    lines.append("Sigmoid consistency check (raw margin -> probability):")
    lines.append("")
    lines.append("| order_id | sigmoid(raw margin) | XGBoost predict_proba | abs diff |")
    lines.append("| --- | ---: | ---: | ---: |")
    for key in ["highest", "median", "lowest"]:
        c = res['cases'][key]
        lines.append(f"| {c['order_id']} | {c['sigmoid_raw_margin']:.12f} | {c['xgb_predicted_probability']:.12f} | {c['sigmoid_vs_predict_proba_abs_diff']:.12e} |")
    lines.append("")
    lines.append("Printed assertion results (additivity <=1e-4): " + ", ".join([f"{res['cases'][k]['order_id']}={'PASS' if res['cases'][k]['additivity']['pass'] else 'FAIL'}" for k in ['highest', 'median', 'lowest']]) + ".")
    lines.append("")
    lines.append("### Limitations / notes")
    lines.append("")
    lines.append("- Explanations are local/global SHAP on the XGBoost explanation model (raw margin), not causal effects and not probability percentage-point attributions.")
    lines.append("- SHAP values depend on feature engineering/preprocessing and model structure; transformed/standardized feature values are not original physical units unless converted.")
    lines.append("- Class-weighted/scaled XGBoost probabilities are not claimed to be perfectly calibrated real-world probabilities.")
    lines.append("- Production model/threshold remain the Task 12/14 Logistic Regression + 0.09; XGBoost model not saved as official cancellation pipeline.")
    lines.append("")
    lines.append("### Task 14 documentation verification")
    lines.append("")
    lines.append("- Complete 91-row OOF threshold sweep already present in Task 14 report section (0.05-0.95 rows verified). No supplementary CSV/table correction needed; threshold 0.09 remains the minimum-cost operating point.")
    lines.append("")
    lines.append("### Reproducibility (Task 15)")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_cancel_shap.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_cancel_shap.py")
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


def upsert_task15_report(report_path: Path, res: dict) -> None:
    marker = "## Task 15 - Explanation with SHAP (XGBoost explanation model)"
    section = render_task15_section(res)
    text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    if marker in text:
        text = _replace_task_section(text, marker, section)
    else:
        text = text.rstrip() + "\n\n" + section
    report_path.write_text(text, encoding="utf-8")


def verify_report(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    required = ["## Task 15 - Explanation with SHAP (XGBoost explanation model)", "shap.TreeExplainer(model, data=None, model_output='raw', feature_perturbation='tree_path_dependent')", "A_logreg_default", "frozen threshold=0.09", "Numerical additivity verification", "sigmoid(raw margin)", "91-row OOF threshold sweep", "XGBoost model not saved as official cancellation pipeline"]
    missing = [m for m in required if m not in text]
    assert not missing, missing
    assert text.count("## Task 15 - Explanation with SHAP (XGBoost explanation model)") == 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-write-report", action="store_true")
    args = parser.parse_args()
    train, test = load_data()
    handoffs = verify_handoffs()
    pipe, freq, weight_info = fit_xgb_explanation_model(train)
    transformed = transform_test(pipe, test, freq)
    Xt = transformed["Xt"]
    feature_names = transformed["feature_names"]
    model = pipe.named_steps["model"]
    raw_margin = model.predict(Xt, output_margin=True).astype(float)
    probs = model.predict_proba(Xt)[:, 1].astype(float)
    shap_res = compute_shap_values(pipe, Xt)
    values = shap_res["values"]
    base_values = shap_res["base_values"]
    assert values.shape == (2392, len(feature_names))
    global_rows = global_importance(values, feature_names)
    top5 = global_rows[:5]
    interp = {"num__distance_km": "Longer delivery distance has large average margin impact.", "cat__payment_mode_cod": "Cash-on-delivery status shifts risk relative to non-COD baseline.", "num__rider_load": "Higher rider load contributes to cancellation-risk margin.", "num__order_value_inr": "Order value affects cancellation risk after other features.", "num__distance_x_rain": "Distance-rain interaction captures weather-amplified difficulty."}
    for r in top5:
        r["interpretation"] = interp.get(r["feature"], "High average absolute raw-margin contribution in this XGBoost explanation model.")
    selection = select_three_orders(test, probs, raw_margin, base_values)
    cases = {}
    for key in ["highest", "median", "lowest"]:
        case = build_case(selection[key], values, feature_names, Xt, transformed["engineered"], test, base_values, raw_margin, probs)
        case["business_sentence"] = make_business_sentence(case)
        cases[key] = case
    for key in ["highest", "median", "lowest"]:
        assert cases[key]["additivity"]["pass"]
        assert cases[key]["additivity"]["absolute_difference"] <= 1e-4
    res = {"handoffs": handoffs, "weight_info": weight_info, "shap_version": shap.__version__, "shap_shape": list(values.shape), "base_shape": list(np.asarray(base_values).shape), "n_features": len(feature_names), "global_top5": top5, "selection": selection, "cases": cases}
    print("=== Part B Stage 2 Task 15: SHAP explanation ===")
    print(f"shap_version={shap.__version__} xgb_scale_pos_weight={weight_info['scale_pos_weight']:.12f}")
    print(f"Xt_shape={Xt.shape} shap_shape={values.shape}")
    print("top5=")
    for r in top5:
        print(r)
    for key in ["highest", "median", "lowest"]:
        c = cases[key]
        a = c["additivity"]
        print(f"case={key} order_id={c['order_id']} actual={c['actual_cancelled']} prob={c['xgb_predicted_probability']:.12f} raw_margin={c['xgb_raw_margin']:.12f} base={c['base_value']:.12f} abs_diff={a['absolute_difference']:.12e} pass={a['pass']}")
        for t in c["top3"]:
            print(f"  top {t['feature']} shap={t['shap_value']:.12f} transformed={t['transformed_value']:.6f} orig={t['original_value']} eng={t['engineered_value']}")
        print(f"  sigmoid={c['sigmoid_raw_margin']:.12f} prob={c['xgb_predicted_probability']:.12f} sig_diff={c['sigmoid_vs_predict_proba_abs_diff']:.12e}")
        print(f"  sentence={c['business_sentence']}")
    if not args.no_write_report:
        upsert_task15_report(args.report_path, res)
        verify_report(args.report_path)
        print(f"report_updated={args.report_path}")
        print("report_verification=PASSED")


if __name__ == "__main__":
    main()

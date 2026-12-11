"""
Part B Stage 2 - Task 14: threshold tuning by business cost.

Uses training-only out-of-fold probabilities from the Task 12 selected model
(A_logreg_default) to choose a decision threshold minimizing business cost.
Test set is evaluated only after the threshold is frozen.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from features import restaurant_frequency_counts  # noqa: E402
from partB_cancel_comparison import (  # noqa: E402
    APPROACH_CONFIGS,
    build_pipeline,
    make_cv,
    materialize_folds,
    validate_folds,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
TASK12_JSON = REPO_ROOT / "experiments" / "task12_cv_comparison.json"
THRESHOLD_JSON = REPO_ROOT / "models" / "cancel_threshold.json"

TARGET = "cancelled"
POSITIVE = 1
NEGATIVE = 0
SELECTED_APPROACH = "A_logreg_default"
THRESHOLD_GRID = [i / 100 for i in range(5, 96)]  # 0.05..0.95 step 0.01 via integer hundredths
FN_COST_INR = 120
FP_COST_INR = 15
PR_AUC_CONVENTION = "average_precision_score (sklearn AP; no interpolation)"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    for df, n in [(train, 9568), (test, 2392)]:
        assert len(df) == n
        assert TARGET in df.columns
        assert set(pd.unique(df[TARGET])).issubset({0, 1})
        assert df[TARGET].isna().sum() == 0
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))
    return train, test


def verify_task12_folds(train: pd.DataFrame) -> list[dict]:
    y = train[TARGET].astype(int)
    folds = materialize_folds(y, make_cv())
    validate_folds(folds, y)
    ref = json.loads(TASK12_JSON.read_text(encoding="utf-8"))["folds"]
    assert len(ref) == len(folds) == 5
    for r, f in zip(ref, folds):
        assert r["fold"] == f["fold"]
        assert r["fit_idx"] == f["fit_idx"].tolist()
        assert r["val_idx"] == f["val_idx"].tolist()
        for k in ["fit_n","val_n","fit_neg","fit_pos","val_neg","val_pos"]:
            assert r[k] == f[k]
    return folds


def verify_selected_classifier() -> dict:
    data = json.loads(TASK12_JSON.read_text(encoding="utf-8"))
    winner = data["winner"]
    assert winner["approach"] == SELECTED_APPROACH
    assert abs(winner["mean_pr_auc"] - 0.265118297854) < 1e-9
    cfg = APPROACH_CONFIGS[SELECTED_APPROACH]
    assert cfg["model"] == "LogisticRegression()"
    assert cfg["encoding"] == "drop='first'"
    assert cfg["sampler"] == "none"
    pipe = build_pipeline(SELECTED_APPROACH, restaurant_frequency_counts(pd.read_csv(TRAIN_PATH)))
    model = pipe.named_steps["model"]
    assert model.__class__.__name__ == "LogisticRegression"
    assert model.get_params()["class_weight"] is None
    assert [s[0] for s in pipe.steps] == ["features", "preprocess", "model"]
    return {"winner": winner, "config": cfg}


def generate_oof_predictions(train: pd.DataFrame, folds: list[dict]) -> dict:
    y = train[TARGET].astype(int)
    X = train.drop(columns=[TARGET])
    freq = restaurant_frequency_counts(train)
    oof_prob = np.full(len(train), np.nan, dtype=float)
    oof_fold = np.zeros(len(train), dtype=int)
    fold_rows = []
    for fold in folds:
        fit_idx, val_idx = fold["fit_idx"], fold["val_idx"]
        pipe = build_pipeline(SELECTED_APPROACH, freq)
        X_fit, y_fit = X.iloc[fit_idx], y.iloc[fit_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            pipe.fit(X_fit, y_fit)
            probs = pipe.predict_proba(X_val)[:, 1]
        assert len(probs) == len(val_idx)
        assert np.isnan(oof_prob[val_idx]).all(), "validation overlap / duplicate assignment"
        oof_prob[val_idx] = probs
        oof_fold[val_idx] = fold["fold"]
        fold_pr = float(average_precision_score(y_val, probs))
        fold_rows.append({
            "fold": fold["fold"],
            "fit_n": int(len(fit_idx)),
            "val_n": int(len(val_idx)),
            "val_pos": int((y_val==1).sum()),
            "val_neg": int((y_val==0).sum()),
            "fold_pr_auc": fold_pr,
            "prob_min": float(np.min(probs)),
            "prob_max": float(np.max(probs)),
        })
    # coverage/alignment checks
    assert not np.isnan(oof_prob).any()
    assert np.isfinite(oof_prob).all()
    assert ((oof_prob >= 0) & (oof_prob <= 1)).all()
    assert np.all(oof_fold > 0)
    assert len(np.unique(np.where(oof_fold > 0)[0])) == len(train)
    # each row exactly once: counts by fold sum to total
    assert sum(r["val_n"] for r in fold_rows) == len(train)
    # alignment check: order ids/prob index same frame order; verify by reconstructing via stored y
    # (oof_prob is indexed by original row position; y is same index)
    mean_fold_pr = float(np.mean([r["fold_pr_auc"] for r in fold_rows]))
    pooled_oof_pr = float(average_precision_score(y, oof_prob))
    # reference from task12
    task12_ref = 0.26511829785357544
    assert abs(mean_fold_pr - task12_ref) <= 0.02, (mean_fold_pr, task12_ref)  # reasonable tolerance
    return {
        "oof_prob": oof_prob,
        "oof_fold": oof_fold,
        "fold_rows": fold_rows,
        "mean_fold_pr_auc": mean_fold_pr,
        "pooled_oof_pr_auc": pooled_oof_pr,
        "task12_reference_mean_pr_auc": task12_ref,
        "mean_fold_pr_auc_abs_diff_vs_task12": float(abs(mean_fold_pr - task12_ref)),
    }


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def metrics_at_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    cm = confusion_counts(y_true, preds)
    precision = float(precision_score(y_true, preds, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
    total_cost = FN_COST_INR * cm["fn"] + FP_COST_INR * cm["fp"]
    n = len(y_true)
    cost_per_1000 = total_cost / n * 1000
    # manual precision/recall sanity
    tp,fp,fn,tn = cm["tp"],cm["fp"],cm["fn"],cm["tn"]
    prec_m = tp/(tp+fp) if (tp+fp)>0 else 0.0
    rec_m = tp/(tp+fn) if (tp+fn)>0 else 0.0
    assert abs(prec_m-precision) <= 1e-12
    assert abs(rec_m-recall) <= 1e-12
    assert tn+fp+fn+tp == n
    return {
        "threshold": float(threshold),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total_cost_inr": float(total_cost),
        "cost_per_1000_inr": float(cost_per_1000),
        "n_orders": int(n),
    }


def sweep_thresholds(y_true: np.ndarray, probs: np.ndarray) -> list[dict]:
    rows = [metrics_at_threshold(y_true, probs, t) for t in THRESHOLD_GRID]
    assert len(rows) == 91
    assert abs(rows[0]["threshold"] - 0.05) < 1e-12
    assert abs(rows[-1]["threshold"] - 0.95) < 1e-12
    return rows


def select_threshold(rows: list[dict]) -> dict:
    min_cost = min(r["cost_per_1000_inr"] for r in rows)
    tied = [r for r in rows if abs(r["cost_per_1000_inr"] - min_cost) < 1e-12]
    # tie-break: lowest threshold
    chosen = min(tied, key=lambda r: r["threshold"])
    row_05 = next(r for r in rows if abs(r["threshold"] - 0.50) < 1e-12)
    return {
        "selected": chosen,
        "tied_thresholds": [r["threshold"] for r in tied],
        "min_cost_per_1000_inr": float(min_cost),
        "cost_at_0_5_per_1000_inr": float(row_05["cost_per_1000_inr"]),
        "absolute_reduction_per_1000_inr": float(row_05["cost_per_1000_inr"] - chosen["cost_per_1000_inr"]),
        "pct_reduction_vs_0_5": float((row_05["cost_per_1000_inr"] - chosen["cost_per_1000_inr"]) / row_05["cost_per_1000_inr"] * 100) if row_05["cost_per_1000_inr"] else 0.0,
    }


def build_and_save_threshold(selection: dict) -> dict:
    payload = {
        "threshold": float(selection["selected"]["threshold"]),
        "model": "LogisticRegression() [A_logreg_default]",
        "selection_method": "training OOF business-cost minimization",
        "false_negative_cost_inr": FN_COST_INR,
        "false_positive_cost_inr": FP_COST_INR,
        "oof_cost_per_1000": float(selection["selected"]["cost_per_1000_inr"]),
    }
    THRESHOLD_JSON.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    loaded = json.loads(THRESHOLD_JSON.read_text(encoding="utf-8"))
    assert loaded["threshold"] == payload["threshold"]
    assert loaded["model"] == payload["model"]
    assert loaded["selection_method"] == payload["selection_method"]
    assert loaded["false_negative_cost_inr"] == FN_COST_INR
    assert loaded["false_positive_cost_inr"] == FP_COST_INR
    assert abs(loaded["oof_cost_per_1000"] - payload["oof_cost_per_1000"]) < 1e-12
    return loaded


def fit_final_and_evaluate_test(train: pd.DataFrame, test: pd.DataFrame, frozen_threshold: float) -> dict:
    freq = restaurant_frequency_counts(train)
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].astype(int)
    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int)
    pipe = build_pipeline(SELECTED_APPROACH, freq)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
    assert len(probs) == len(test)
    res_05 = metrics_at_threshold(y_test.to_numpy(), probs, 0.5)
    res_sel = metrics_at_threshold(y_test.to_numpy(), probs, frozen_threshold)
    # sanity checks
    for r in [res_05, res_sel]:
        assert r["tn"] + r["fp"] + r["fn"] + r["tp"] == 2392
        assert r["tn"] + r["fp"] == 2235
        assert r["fn"] + r["tp"] == 157
    # expected 0.5 baseline from Task 11
    expected_05 = {"tn":2227,"fp":8,"fn":144,"tp":13}
    matches_05 = all(res_05[k]==expected_05[k] for k in expected_05)
    expected_total_05 = 17400.0
    expected_cost1000_05 = expected_total_05 / 2392 * 1000
    # dummy baseline
    dummy_total = FN_COST_INR * 157 + FP_COST_INR * 0
    dummy_cost1000 = dummy_total / 2392 * 1000
    abs_reduction = res_05["cost_per_1000_inr"] - res_sel["cost_per_1000_inr"]
    pct_reduction = (abs_reduction / res_05["cost_per_1000_inr"] * 100) if res_05["cost_per_1000_inr"] else 0.0
    return {
        "at_0_5": res_05,
        "at_selected": res_sel,
        "matches_task11_0_5": matches_05,
        "expected_task11_0_5": expected_05,
        "expected_total_cost_0_5": expected_total_05,
        "expected_cost_per_1000_0_5": float(expected_cost1000_05),
        "dummy_total_cost_inr": float(dummy_total),
        "dummy_cost_per_1000_inr": float(dummy_cost1000),
        "absolute_reduction_per_1000_inr_vs_0_5": float(abs_reduction),
        "pct_reduction_vs_0_5": float(pct_reduction),
    }


def _fmt(x: float) -> str:
    return f"{x:.6f}"


def render_task14_section(oof: dict, sweep: list[dict], selection: dict, threshold_json: dict, test_res: dict) -> str:
    s = selection["selected"]
    r05 = test_res["at_0_5"]
    rs = test_res["at_selected"]
    lines = []
    lines.append("## Task 14 - Threshold tuning by business cost")
    lines.append("")
    lines.append("### Setup")
    lines.append("")
    lines.append("- Selected classifier (Task 12, unchanged): `A_logreg_default` = `LogisticRegression()` (default params/class_weight=None), mean CV PR-AUC=0.265118297854. No hyperparameter/feature/class-weight/preprocessing changes.")
    lines.append("- Pipeline reused via Task 12 builders: `FunctionTransformer(build_features, kw_args={'freq_counts': frozen train freq})` -> median+scale numeric / most-frequent+one-hot(`drop='first'`, `handle_unknown='ignore'`) -> `LogisticRegression()`. Forbidden cols excluded from transformed inputs.")
    lines.append("- Threshold selection used training data only (`data/train.csv`, 9568 rows). Test set was untouched until threshold was frozen and saved.")
    lines.append("")
    lines.append("### OOF probability generation (train only)")
    lines.append("")
    lines.append("- Reused exact 5 stratified CV folds from Task 12 (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), verified against `experiments/task12_cv_comparison.json` (indices/counts match).")
    lines.append("- Per fold: fresh pipeline fitted on fitting partition only (preprocessing learned inside fold); positive-class probabilities predicted on validation partition; stored at original training-row positions.")
    lines.append("- Coverage checks: exactly 9568 OOF probabilities; every row received exactly one prediction; no NaN/inf; all in [0,1]; no fit/val overlap (Task 12 fold validation).")
    lines.append("")
    lines.append("| Fold | fit n | val n | val pos | val neg | fold PR-AUC |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in oof["fold_rows"]:
        lines.append(f"| {r['fold']} | {r['fit_n']} | {r['val_n']} | {r['val_pos']} | {r['val_neg']} | {_fmt(r['fold_pr_auc'])} |")
    lines.append("")
    lines.append(f"Mean fold PR-AUC: {_fmt(oof['mean_fold_pr_auc'])} (Task 12 reference 0.265118297854; abs diff {_fmt(oof['mean_fold_pr_auc_abs_diff_vs_task12'])}, within tolerance). Pooled OOF PR-AUC: {_fmt(oof['pooled_oof_pr_auc'])} (distinct metric; not required to equal mean fold PR-AUC).")
    lines.append("")
    lines.append("### Business-cost threshold sweep (pooled training OOF)")
    lines.append("")
    lines.append("Cost formula (assignment): `total_cost = 120 * FN + 15 * FP` (INR). Normalized: `cost_per_1000 = total_cost / n_orders * 1000`.")
    lines.append("")
    lines.append("Grid: 0.05 to 0.95 step 0.01 (91 thresholds, integer-hundredths generation). Decision rule: `prediction = (probability >= threshold)`. Metrics use `zero_division=0` where applicable.")
    lines.append("")
    lines.append("| threshold | TN | FP | FN | TP | precision | recall | f1 | total_cost_inr | cost_per_1000_inr |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sweep:
        lines.append(f"| {r['threshold']:.2f} | {r['tn']} | {r['fp']} | {r['fn']} | {r['tp']} | {_fmt(r['precision'])} | {_fmt(r['recall'])} | {_fmt(r['f1'])} | {_fmt(r['total_cost_inr'])} | {_fmt(r['cost_per_1000_inr'])} |")
    lines.append("")
    tied = selection["tied_thresholds"]
    lines.append(f"Selected threshold (minimum unrounded OOF cost_per_1000): **{s['threshold']:.2f}** (cost_per_1000={_fmt(s['cost_per_1000_inr'])} INR). Tied minimum-cost thresholds: {', '.join(f'{t:.2f}' for t in tied) if tied else 'none'}. Tie-break rule (if any): lowest threshold (favors cancellation detection); not needed beyond recorded tie set.")
    lines.append("")
    lines.append(f"OOF cost at 0.50: {_fmt(selection['cost_at_0_5_per_1000_inr'])} INR/1000. Selected OOF cost: {_fmt(selection['min_cost_per_1000_inr'])} INR/1000. Absolute reduction: {_fmt(selection['absolute_reduction_per_1000_inr'])} INR/1000 ({_fmt(selection['pct_reduction_vs_0_5'])}%).")
    lines.append("")
    lines.append("### Frozen threshold artifact")
    lines.append("")
    lines.append(f"Saved before test evaluation: `models/cancel_threshold.json`")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(threshold_json, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("### Held-out test evaluation (after threshold frozen)")
    lines.append("")
    lines.append("Fresh selected pipeline fit on all 9568 training rows; evaluated on `data/test.csv` (2392 rows, 2235 neg / 157 pos). Same probabilities evaluated at frozen threshold and at 0.5.")
    lines.append("")
    lines.append("Confusion matrix at threshold 0.50:")
    lines.append("")
    lines.append("| | Pred 0 | Pred 1 |")
    lines.append("| --- | ---: | ---: |")
    lines.append(f"| Actual 0 | TN={r05['tn']} | FP={r05['fp']} |")
    lines.append(f"| Actual 1 | FN={r05['fn']} | TP={r05['tp']} |")
    lines.append("")
    lines.append(f"Confusion matrix at selected threshold {s['threshold']:.2f}:")
    lines.append("")
    lines.append("| | Pred 0 | Pred 1 |")
    lines.append("| --- | ---: | ---: |")
    lines.append(f"| Actual 0 | TN={rs['tn']} | FP={rs['fp']} |")
    lines.append(f"| Actual 1 | FN={rs['fn']} | TP={rs['tp']} |")
    lines.append("")
    lines.append("| Operating point | threshold | TN | FP | FN | TP | precision | recall | f1 | total_cost_inr | cost_per_1000_inr |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, r in [("Default 0.50", r05), (f"Selected {s['threshold']:.2f}", rs)]:
        lines.append(f"| {name} | {r['threshold']:.2f} | {r['tn']} | {r['fp']} | {r['fn']} | {r['tp']} | {_fmt(r['precision'])} | {_fmt(r['recall'])} | {_fmt(r['f1'])} | {_fmt(r['total_cost_inr'])} | {_fmt(r['cost_per_1000_inr'])} |")
    lines.append("")
    lines.append(f"Test cost comparison (selected vs 0.50): absolute reduction {_fmt(test_res['absolute_reduction_per_1000_inr_vs_0_5'])} INR/1000 ({_fmt(test_res['pct_reduction_vs_0_5'])}%).")
    lines.append(f"Dummy never-cancel baseline (test): total {test_res['dummy_total_cost_inr']:.2f} INR, {_fmt(test_res['dummy_cost_per_1000_inr'])} INR/1000.")
    lines.append(f"Task 11 0.5 confusion reference match: {'YES' if test_res['matches_task11_0_5'] else 'NO'} (expected TN=2227 FP=8 FN=144 TP=13, total 17400 INR, cost/1000={_fmt(test_res['expected_cost_per_1000_0_5'])}).")
    lines.append("")
    lines.append("### Business interpretation")
    lines.append("")
    lines.append(f"- The selected threshold ({s['threshold']:.2f}) is {'lower' if s['threshold'] < 0.5 else ('higher' if s['threshold']>0.5 else 'equal to')} 0.50, trading more false-positive flags for fewer missed cancellations under the assignment cost assumptions (FN=120 INR, FP=15 INR).")
    lines.append(f"- Versus 0.50 on test: additional cancellations detected = {r05['fn'] - rs['fn']} (FN {r05['fn']}->{rs['fn']}); additional false-positive flags = {rs['fp'] - r05['fp']} (FP {r05['fp']}->{rs['fp']}); net test cost change = {_fmt(test_res['absolute_reduction_per_1000_inr_vs_0_5'])} INR/1000 ({_fmt(test_res['pct_reduction_vs_0_5'])}%).")
    lines.append("- Threshold changes only the decision rule (`prob >= threshold`); it does not change predicted probabilities, their ranking, PR-AUC, or model parameters.")
    lines.append("- The test set was not used to optimize/select the threshold; using test data for selection would leak evaluation information and bias the reported operating-point cost.")
    lines.append("- Probabilities are model scores used for ranking/thresholding; this report does not claim perfect calibration without calibration evidence.")
    lines.append("")
    lines.append("### Reproducibility (Task 14)")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_cancel_threshold.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_cancel_threshold.py")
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


def upsert_task14_report(report_path: Path, oof: dict, sweep: list[dict], selection: dict, threshold_json: dict, test_res: dict) -> None:
    marker = "## Task 14 - Threshold tuning by business cost"
    section = render_task14_section(oof, sweep, selection, threshold_json, test_res)
    text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    if marker in text:
        text = _replace_task_section(text, marker, section)
    else:
        insert_before = text.find("\n## Task 15")
        if insert_before != -1:
            text = text[:insert_before].rstrip() + "\n\n" + section + "\n\n" + text[insert_before + 1:].lstrip("\n")
        else:
            text = text.rstrip() + "\n\n" + section
    report_path.write_text(text.rstrip() + "\n", encoding="utf-8")


def verify_report(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    required = [
        "## Task 14 - Threshold tuning by business cost",
        "A_logreg_default",
        "experiments/task12_cv_comparison.json",
        "total_cost = 120 * FN + 15 * FP",
        "91 thresholds",
        "models/cancel_threshold.json",
        "Task 11 0.5 confusion reference match",
        "Dummy never-cancel baseline",
        "The test set was not used to optimize/select the threshold",
        "Threshold changes only the decision rule",
    ]
    # also check 0.05 and 0.95 rows present
    for token in ["| 0.05 |", "| 0.95 |"]:
        assert token in text, token
    missing = [m for m in required if m not in text]
    assert not missing, missing
    assert text.count("## Task 14 - Threshold tuning by business cost") == 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-write-report", action="store_true")
    parser.add_argument("--no-write-threshold", action="store_true")
    args = parser.parse_args()

    train, test = load_data()
    selected_info = verify_selected_classifier()
    folds = verify_task12_folds(train)
    oof = generate_oof_predictions(train, folds)
    sweep = sweep_thresholds(train[TARGET].astype(int).to_numpy(), oof["oof_prob"])
    selection = select_threshold(sweep)

    # freeze threshold before test
    if args.no_write_threshold:
        threshold_json = {
            "threshold": float(selection["selected"]["threshold"]),
            "model": "LogisticRegression() [A_logreg_default]",
            "selection_method": "training OOF business-cost minimization",
            "false_negative_cost_inr": FN_COST_INR,
            "false_positive_cost_inr": FP_COST_INR,
            "oof_cost_per_1000": float(selection["selected"]["cost_per_1000_inr"]),
        }
    else:
        threshold_json = build_and_save_threshold(selection)

    frozen_threshold = float(threshold_json["threshold"])
    test_res = fit_final_and_evaluate_test(train, test, frozen_threshold)

    print("=== Part B Stage 2 Task 14: threshold tuning ===")
    print(f"selected={selected_info['winner']['approach']} mean_cv_pr_auc={selected_info['winner']['mean_pr_auc']}")
    print(f"oof_n={len(oof['oof_prob'])} mean_fold_pr_auc={oof['mean_fold_pr_auc']:.12f} pooled_oof_pr_auc={oof['pooled_oof_pr_auc']:.12f} diff_vs_task12={oof['mean_fold_pr_auc_abs_diff_vs_task12']:.12e}")
    for r in oof['fold_rows']:
        print(f"fold={r['fold']} val_n={r['val_n']} pr_auc={r['fold_pr_auc']:.12f}")
    print(f"sweep_rows={len(sweep)} first={sweep[0]['threshold']:.2f} last={sweep[-1]['threshold']:.2f}")
    print(f"selected_threshold={selection['selected']['threshold']:.2f} selected_cost_per_1000={selection['min_cost_per_1000_inr']:.12f} cost_0_5={selection['cost_at_0_5_per_1000_inr']:.12f} abs_reduction={selection['absolute_reduction_per_1000_inr']:.12f} pct_reduction={selection['pct_reduction_vs_0_5']:.12f}")
    print(f"tied_thresholds={selection['tied_thresholds']}")
    # five lowest
    lowest5 = sorted(sweep, key=lambda r: (r['cost_per_1000_inr'], r['threshold']))[:5]
    print("lowest5=" + json.dumps([{k:lowest5i[k] for k in ['threshold','cost_per_1000_inr','fn','fp','precision','recall']} for lowest5i in lowest5]))
    print(f"test_0_5={test_res['at_0_5']}")
    print(f"test_selected={test_res['at_selected']}")
    print(f"test_matches_task11_0_5={test_res['matches_task11_0_5']} test_reduction_abs={test_res['absolute_reduction_per_1000_inr_vs_0_5']:.12f} test_reduction_pct={test_res['pct_reduction_vs_0_5']:.12f}")
    print(f"dummy_test_cost_per_1000={test_res['dummy_cost_per_1000_inr']:.12f}")
    print(f"threshold_json={threshold_json}")

    if not args.no_write_report:
        upsert_task14_report(args.report_path, oof, sweep, selection, threshold_json, test_res)
        verify_report(args.report_path)
        print(f"report_updated={args.report_path}")
        print("report_verification=PASSED")


if __name__ == "__main__":
    main()

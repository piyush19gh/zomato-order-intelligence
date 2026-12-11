"""
Part B Stage 2 - Task 12: resampling inside the validation loop.

Compares 5 leak-free approaches using identical stratified 5-fold CV on the
training split only. No test-set model selection/evaluation.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    make_feature_step,
    make_preprocessor,
    restaurant_frequency_counts,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
JSON_PATH = REPO_ROOT / "experiments" / "task12_cv_comparison.json"

TARGET = "cancelled"
POSITIVE = 1
THRESHOLD = 0.5
CV_N_SPLITS = 5
CV_SHUFFLE = True
CV_RANDOM_STATE = 42
PR_AUC_CONVENTION = "average_precision_score (sklearn AP; no interpolation)"
STD_DDOF = 0  # documented convention

APPROACHES = [
    "A_logreg_default",
    "B_logreg_balanced",
    "C_logreg_smote",
    "D_rf_balanced",
    "E_xgboost_scaled",
]

APPROACH_CONFIGS = {
    "A_logreg_default": {
        "name": "A. LogisticRegression (default)",
        "model": "LogisticRegression()",
        "encoding": "drop='first'",
        "sampler": "none",
    },
    "B_logreg_balanced": {
        "name": "B. LogisticRegression (class_weight='balanced')",
        "model": "LogisticRegression(class_weight='balanced')",
        "encoding": "drop='first'",
        "sampler": "none",
    },
    "C_logreg_smote": {
        "name": "C. LogisticRegression + SMOTE (imblearn Pipeline, training folds only)",
        "model": "LogisticRegression()",
        "encoding": "drop='first'",
        "sampler": "SMOTE(sampling_strategy='auto', random_state=42, k_neighbors=5)",
    },
    "D_rf_balanced": {
        "name": "D. RandomForestClassifier (class_weight='balanced')",
        "model": "RandomForestClassifier(n_estimators=200, class_weight='balanced', min_samples_leaf=10, random_state=42, n_jobs=-1)",
        "encoding": "full one-hot",
        "sampler": "none",
    },
    "E_xgboost_scaled": {
        "name": "E. XGBClassifier (scale_pos_weight from fitting fold)",
        "model": "XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, objective='binary:logistic', eval_metric='logloss', tree_method='hist', random_state=42, n_jobs=1) + fold-specific scale_pos_weight",
        "encoding": "full one-hot",
        "sampler": "none",
    },
}


def load_train() -> pd.DataFrame:
    train = pd.read_csv(TRAIN_PATH)
    assert len(train) == 9568
    assert TARGET in train.columns
    assert train[TARGET].isna().sum() == 0
    assert set(pd.unique(train[TARGET])).issubset({0, 1})
    return train


def make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_N_SPLITS, shuffle=CV_SHUFFLE, random_state=CV_RANDOM_STATE)


def materialize_folds(y: pd.Series, cv: StratifiedKFold) -> list[dict]:
    """Materialize fold indices once; reuse for all approaches."""
    X_dummy = np.zeros((len(y), 1))
    folds = []
    seen_val = np.zeros(len(y), dtype=int)
    for fold, (fit_idx, val_idx) in enumerate(cv.split(X_dummy, y), start=1):
        fit_idx = np.asarray(fit_idx)
        val_idx = np.asarray(val_idx)
        assert len(np.intersect1d(fit_idx, val_idx)) == 0
        seen_val[val_idx] += 1
        y_fit = y.iloc[fit_idx]
        y_val = y.iloc[val_idx]
        assert set(y_fit.unique()) == {0, 1}
        assert set(y_val.unique()) == {0, 1}
        folds.append({
            "fold": fold,
            "fit_idx": fit_idx,
            "val_idx": val_idx,
            "fit_n": int(len(fit_idx)),
            "val_n": int(len(val_idx)),
            "fit_neg": int((y_fit == 0).sum()),
            "fit_pos": int((y_fit == 1).sum()),
            "val_neg": int((y_val == 0).sum()),
            "val_pos": int((y_val == 1).sum()),
        })
    assert np.all(seen_val == 1), "every observation must appear in validation exactly once"
    return folds


def validate_folds(folds: list[dict], y: pd.Series) -> None:
    assert len(folds) == CV_N_SPLITS
    all_val = np.concatenate([f["val_idx"] for f in folds])
    assert len(all_val) == len(y)
    assert len(np.unique(all_val)) == len(y)
    for f in folds:
        assert len(np.intersect1d(f["fit_idx"], f["val_idx"])) == 0
        assert f["fit_n"] + f["val_n"] == len(y)
        assert f["fit_pos"] > 0 and f["fit_neg"] > 0
        assert f["val_pos"] > 0 and f["val_neg"] > 0
        # natural distribution roughly preserved by stratification
        overall = float((y == 1).mean())
        fold_rate = f["val_pos"] / f["val_n"]
        assert abs(fold_rate - overall) < 0.01


def smote_diagnostic(fold: dict, X_train: pd.DataFrame, y: pd.Series, freq_counts: dict) -> dict:
    """Actual fitting-fold-only SMOTE diagnostic (no validation data used)."""
    X_fit = X_train.iloc[fold["fit_idx"]]
    y_fit = y.iloc[fold["fit_idx"]]
    feat = make_feature_step(freq_counts)
    prep = make_preprocessor(drop_first=True)
    X_fit_eng = feat.transform(X_fit)
    X_fit_prep = prep.fit_transform(X_fit_eng, y_fit)
    sampler = SMOTE(sampling_strategy="auto", random_state=42, k_neighbors=5)
    X_res, y_res = sampler.fit_resample(X_fit_prep, y_fit)
    return {
        "fold": fold["fold"],
        "fit_neg_before": int((y_fit == 0).sum()),
        "fit_pos_before": int((y_fit == 1).sum()),
        "fit_total_before": int(len(y_fit)),
        "fit_neg_after": int((y_res == 0).sum()),
        "fit_pos_after": int((y_res == 1).sum()),
        "fit_total_after": int(len(y_res)),
        "val_neg": fold["val_neg"],
        "val_pos": fold["val_pos"],
        "val_total": fold["val_n"],
    }


def build_pipeline(approach: str, freq_counts: dict, y_fit: pd.Series | None = None) -> Pipeline | ImbPipeline:
    if approach == "A_logreg_default":
        return Pipeline([
            ("features", make_feature_step(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=True)),
            ("model", LogisticRegression()),
        ])
    if approach == "B_logreg_balanced":
        return Pipeline([
            ("features", make_feature_step(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=True)),
            ("model", LogisticRegression(class_weight="balanced")),
        ])
    if approach == "C_logreg_smote":
        return ImbPipeline([
            ("features", make_feature_step(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=True)),
            ("sampler", SMOTE(sampling_strategy="auto", random_state=42, k_neighbors=5)),
            ("model", LogisticRegression()),
        ])
    if approach == "D_rf_balanced":
        return Pipeline([
            ("features", make_feature_step(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=False)),
            ("model", RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                min_samples_leaf=10,
                random_state=42,
                n_jobs=-1,
            )),
        ])
    if approach == "E_xgboost_scaled":
        assert y_fit is not None
        neg = int((y_fit == 0).sum())
        pos = int((y_fit == 1).sum())
        scale_pos_weight = neg / pos
        return Pipeline([
            ("features", make_feature_step(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=False)),
            ("model", XGBClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.1,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=42,
                n_jobs=1,
                scale_pos_weight=scale_pos_weight,
            )),
        ])
    raise ValueError(approach)


def evaluate_fold(pipe, X_fit: pd.DataFrame, y_fit: pd.Series, X_val: pd.DataFrame, y_val: pd.Series) -> dict:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(X_fit, y_fit)
        probs = pipe.predict_proba(X_val)[:, 1]
    preds = (probs >= THRESHOLD).astype(int)
    y_true = y_val.astype(int).to_numpy()
    return {
        "n_fit": int(len(y_fit)),
        "n_val": int(len(y_val)),
        "val_pos": int((y_true == 1).sum()),
        "val_neg": int((y_true == 0).sum()),
        "precision": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "prob_min": float(np.min(probs)),
        "prob_max": float(np.max(probs)),
        "n_warnings": len(caught),
    }


def run_comparison(train: pd.DataFrame) -> dict:
    y = train[TARGET].astype(int)
    X = train.drop(columns=[TARGET])
    freq_counts = restaurant_frequency_counts(train)
    cv = make_cv()
    folds = materialize_folds(y, cv)
    validate_folds(folds, y)

    smote_evidence = [smote_diagnostic(f, X, y, freq_counts) for f in folds]
    # sanity: SMOTE diagnostics used fitting folds only and increased minority
    for ev, fold in zip(smote_evidence, folds):
        assert ev["fit_total_before"] == fold["fit_n"]
        assert ev["val_total"] == fold["val_n"]
        assert ev["fit_pos_after"] > ev["fit_pos_before"]
        assert ev["fit_neg_after"] == ev["fit_neg_before"]
        assert ev["val_pos"] == fold["val_pos"]
        assert ev["val_neg"] == fold["val_neg"]

    fold_results = []
    xgb_fold_weights = []
    for fold in folds:
        X_fit = X.iloc[fold["fit_idx"]]
        y_fit = y.iloc[fold["fit_idx"]]
        X_val = X.iloc[fold["val_idx"]]
        y_val = y.iloc[fold["val_idx"]]
        # fold-specific XGBoost weight from fitting fold only
        xgb_weight = float((y_fit == 0).sum() / (y_fit == 1).sum())
        xgb_fold_weights.append({"fold": fold["fold"], "fit_neg": int((y_fit==0).sum()), "fit_pos": int((y_fit==1).sum()), "scale_pos_weight": xgb_weight})
        for approach in APPROACHES:
            pipe = build_pipeline(approach, freq_counts=freq_counts, y_fit=y_fit)
            # verify SMOTE pipeline structure when relevant
            if approach == "C_logreg_smote":
                assert isinstance(pipe, ImbPipeline)
                assert "sampler" in pipe.named_steps
                assert pipe.named_steps["sampler"].__class__.__name__ == "SMOTE"
            metrics = evaluate_fold(pipe, X_fit, y_fit, X_val, y_val)
            metrics.update({
                "approach": approach,
                "approach_name": APPROACH_CONFIGS[approach]["name"],
                "fold": fold["fold"],
            })
            # no leakage: prediction count must equal validation size
            assert metrics["n_val"] == fold["val_n"]
            fold_results.append(metrics)

    assert len(fold_results) == 25

    summary_rows = []
    for approach in APPROACHES:
        rows = [r for r in fold_results if r["approach"] == approach]
        assert len(rows) == 5
        summary_rows.append({
            "approach": approach,
            "approach_name": APPROACH_CONFIGS[approach]["name"],
            "mean_precision": float(np.mean([r["precision"] for r in rows])),
            "mean_recall": float(np.mean([r["recall"] for r in rows])),
            "mean_f1": float(np.mean([r["f1"] for r in rows])),
            "mean_pr_auc": float(np.mean([r["pr_auc"] for r in rows])),
            "std_pr_auc": float(np.std([r["pr_auc"] for r in rows], ddof=STD_DDOF)),
            "mean_roc_auc": float(np.mean([r["roc_auc"] for r in rows])),
        })

    ranked = sorted(summary_rows, key=lambda r: r["mean_pr_auc"], reverse=True)
    winner = ranked[0]
    runner_up = ranked[1]
    diff = float(winner["mean_pr_auc"] - runner_up["mean_pr_auc"])
    # near-tie reference: winning approach's fold std (stated convention); also report runner-up std
    near_tie = diff < float(winner["std_pr_auc"])
    return {
        "n_train": int(len(train)),
        "class_counts": {"neg": int((y==0).sum()), "pos": int((y==1).sum())},
        "cv": {"n_splits": CV_N_SPLITS, "shuffle": CV_SHUFFLE, "random_state": CV_RANDOM_STATE, "std_ddof": STD_DDOF},
        "folds": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k,v in f.items()} for f in folds],
        "smote_evidence": smote_evidence,
        "xgb_fold_weights": xgb_fold_weights,
        "fold_results": fold_results,
        "summary_rows": summary_rows,
        "ranked": ranked,
        "winner": winner,
        "runner_up": runner_up,
        "winner_runner_up_diff": diff,
        "near_tie_reference": "winner_fold_std_pr_auc",
        "near_tie": near_tie,
        "freq_counts_len": len(freq_counts),
    }


def _fmt(x: float) -> str:
    return f"{x:.6f}"


def render_task12_section(res: dict) -> str:
    lines = []
    lines.append("## Task 12 - Resampling inside the validation loop")
    lines.append("")
    lines.append("### Protocol (training data only)")
    lines.append("")
    lines.append("- Data: `data/train.csv` only (9568 rows; cancelled=626, not-cancelled=8942). `data/test.csv` was **not** used for Task 12 model fitting, scoring, or selection.")
    lines.append("- CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`; the same 5 fold-index pairs were materialized once and reused for all 5 approaches.")
    lines.append("- Leakage controls: `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` with frozen train frequency dictionary; all preprocessing/encoding/imputation/scaling fit inside each fitting fold only; forbidden columns (`refund_issued`, `delivery_time_min`, `cancelled` target, raw IDs/timestamps/audit flags) excluded by feature contract.")
    lines.append("- Scoring: positive-class probabilities for PR-AUC (`average_precision_score`) and ROC-AUC; threshold 0.5 for precision/recall/F1 (`zero_division=0`). PR-AUC fold std uses `ddof=0` (documented).")
    lines.append("- No hyperparameter tuning, no threshold tuning, no early stopping, no test-set selection.")
    lines.append("")
    lines.append("### Five compared approaches")
    lines.append("")
    lines.append("| Approach | Model/config | Encoding | Sampler / imbalance handling |")
    lines.append("| --- | --- | --- | --- |")
    for k in APPROACHES:
        c = APPROACH_CONFIGS[k]
        lines.append(f"| {c['name']} | `{c['model']}` | {c['encoding']} | {c['sampler']} |")
    lines.append("")
    lines.append("SMOTE pipeline structure (C only): `ImbPipeline([('features', FunctionTransformer(build_features,...)), ('preprocess', fitted train-fold preprocessor), ('sampler', SMOTE(sampling_strategy='auto', random_state=42, k_neighbors=5)), ('model', LogisticRegression())])`. SMOTE is inside `imblearn.pipeline.Pipeline` (not sklearn Pipeline) and is fit/resampled only on each CV fitting fold; validation folds are never resampled.")
    lines.append("")
    lines.append("XGBoost `scale_pos_weight` was computed per fitting fold as `(neg/pos)` from fitting labels only (not validation labels): " + ", ".join([f"fold {r['fold']}={r['scale_pos_weight']:.6f} ({r['fit_neg']}/{r['fit_pos']})" for r in res['xgb_fold_weights']]) + ".")
    lines.append("")
    lines.append("### SMOTE training-fold-only evidence (actual counts)")
    lines.append("")
    lines.append("| Fold | Fit neg before | Fit pos before | Fit total before | Fit neg after SMOTE | Fit pos after SMOTE | Fit total after | Val neg (unchanged) | Val pos (unchanged) | Val total (unchanged) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["smote_evidence"]:
        lines.append(f"| {r['fold']} | {r['fit_neg_before']} | {r['fit_pos_before']} | {r['fit_total_before']} | {r['fit_neg_after']} | {r['fit_pos_after']} | {r['fit_total_after']} | {r['val_neg']} | {r['val_pos']} | {r['val_total']} |")
    lines.append("")
    lines.append("Evidence: minority class increased in every fitting fold; validation counts unchanged; SMOTE fit_resample applied only to fitting-fold data (diagnostic reproduced per fold). SMOTE interpolation on one-hot encoded categoricals can create fractional synthetic category values (documented limitation).")
    lines.append("")
    lines.append("### Fold-level results (25 model-fold evaluations)")
    lines.append("")
    lines.append("| Approach | Fold | Precision | Recall | F1 | PR-AUC | ROC-AUC |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["fold_results"]:
        lines.append(f"| {r['approach_name']} | {r['fold']} | {_fmt(r['precision'])} | {_fmt(r['recall'])} | {_fmt(r['f1'])} | {_fmt(r['pr_auc'])} | {_fmt(r['roc_auc'])} |")
    lines.append("")
    lines.append("### Comparison summary (mean over 5 folds; PR-AUC std ddof=0)")
    lines.append("")
    lines.append("| Approach | Mean CV precision | Mean CV recall | Mean CV F1 | Mean CV PR-AUC | PR-AUC fold std (ddof=0) | Mean CV ROC-AUC |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["summary_rows"]:
        lines.append(f"| {r['approach_name']} | {_fmt(r['mean_precision'])} | {_fmt(r['mean_recall'])} | {_fmt(r['mean_f1'])} | {_fmt(r['mean_pr_auc'])} | {_fmt(r['std_pr_auc'])} | {_fmt(r['mean_roc_auc'])} |")
    lines.append("")
    w = res["winner"]
    ru = res["runner_up"]
    lines.append("### Selection (Task 12)")
    lines.append("")
    lines.append(f"- Winner (highest unrounded mean CV PR-AUC): **{w['approach_name']}** (mean PR-AUC={w['mean_pr_auc']:.12f}, std={w['std_pr_auc']:.12f}).")
    lines.append(f"- Runner-up: **{ru['approach_name']}** (mean PR-AUC={ru['mean_pr_auc']:.12f}, std={ru['std_pr_auc']:.12f}).")
    lines.append(f"- Absolute mean difference (winner-runner-up): {res['winner_runner_up_diff']:.12f}.")
    if res["near_tie"]:
        lines.append(f"- Near-tie: YES (difference < winner fold std PR-AUC reference = {w['std_pr_auc']:.12f}; convention stated). Runner-up std also shown: {ru['std_pr_auc']:.12f}. Selection still follows pre-registered criterion (highest mean CV PR-AUC); no statistical-significance claim.")
    else:
        lines.append(f"- Near-tie: NO (difference >= winner fold std PR-AUC reference = {w['std_pr_auc']:.12f}; convention stated). Runner-up std also shown: {ru['std_pr_auc']:.12f}.")
    lines.append("- Selection used training-only CV PR-AUC; test set was not used.")
    lines.append("")
    lines.append("### Handoff for Task 14")
    lines.append("")
    lines.append(f"- Selected approach key: `{w['approach']}` ({w['approach_name']}).")
    lines.append("- Reusable builders in `scripts/partB_cancel_comparison.py`: `make_cv()`, `materialize_folds()`, `build_pipeline()`, `run_comparison()` (can be reused for Task 14 out-of-fold probability generation / final fit).")
    lines.append("- Machine-readable summary: `experiments/task12_cv_comparison.json` (approach configs, fold indices/counts, SMOTE evidence, fold results, summary, winner).")
    lines.append("- No final cancellation pipeline/threshold artefact created in Task 12.")
    lines.append("")
    lines.append("### Reproducibility (Task 12)")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_cancel_comparison.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_cancel_comparison.py")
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


def upsert_task12_report(report_path: Path, res: dict) -> None:
    marker = "## Task 12 - Resampling inside the validation loop"
    section = render_task12_section(res)
    text = report_path.read_text(encoding="utf-8") if report_path.exists() else "# Part B Stage 2 - Cancellation-risk classifier\n"
    if marker in text:
        text = _replace_task_section(text, marker, section)
    else:
        text = text.rstrip() + "\n\n" + section
    report_path.write_text(text, encoding="utf-8")


def verify_report(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    required = [
        "## Task 12 - Resampling inside the validation loop",
        "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "ImbPipeline",
        "SMOTE(sampling_strategy='auto', random_state=42, k_neighbors=5)",
        "scale_pos_weight",
        "PR-AUC fold std (ddof=0)",
        "Winner (highest unrounded mean CV PR-AUC)",
        "test set was not used",
        "experiments/task12_cv_comparison.json",
    ]
    missing = [m for m in required if m not in text]
    assert not missing, missing


def save_json(path: Path, res: dict) -> None:
    # make JSON-safe copy (no numpy arrays)
    safe = json.loads(json.dumps(res, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(safe, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--json-path", type=Path, default=JSON_PATH)
    parser.add_argument("--no-write-report", action="store_true")
    args = parser.parse_args()

    train = load_train()
    res = run_comparison(train)

    print("=== Part B Stage 2 Task 12: CV comparison ===")
    print(f"n_train={res['n_train']} class_counts={res['class_counts']}")
    print(f"cv={res['cv']}")
    print("xgb_fold_scale_pos_weight:")
    for r in res['xgb_fold_weights']:
        print(r)
    print("smote_evidence:")
    for r in res['smote_evidence']:
        print(r)
    print("summary:")
    for r in res['summary_rows']:
        print(r)
    print(f"winner={res['winner']['approach']} runner_up={res['runner_up']['approach']} diff={res['winner_runner_up_diff']:.12f} near_tie={res['near_tie']}")

    if not args.no_write_report:
        save_json(args.json_path, res)
        upsert_task12_report(args.report_path, res)
        verify_report(args.report_path)
        print(f"json_written={args.json_path}")
        print(f"report_updated={args.report_path}")
        print("report_verification=PASSED")


if __name__ == "__main__":
    main()

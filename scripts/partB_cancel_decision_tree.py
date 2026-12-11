"""
Part B Stage 2 - Task 13: interpretable tree and pruning.

Fits a Gini decision tree (unrestricted) and a pruned tree selected by
training-only stratified CV (Task 12 folds). No test-set selection.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from features import (  # noqa: E402
    make_feature_step,
    make_preprocessor,
    restaurant_frequency_counts,
)
from partB_cancel_comparison import make_cv, materialize_folds, validate_folds  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
TASK12_JSON = REPO_ROOT / "experiments" / "task12_cv_comparison.json"

TARGET = "cancelled"
POSITIVE = 1
PR_AUC_CONVENTION = "average_precision_score (sklearn AP; no interpolation)"
PARAM_GRID = [
    {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf}
    for max_depth in [2, 3, 4]
    for min_samples_leaf in [10, 25, 50]
]
UNRESTRICTED_CONFIG = {"criterion": "gini", "max_depth": None, "min_samples_leaf": 1, "random_state": 42}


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


def make_tree_pipeline(freq_counts: dict, *, max_depth, min_samples_leaf) -> Pipeline:
    return Pipeline([
        ("features", make_feature_step(freq_counts)),
        ("preprocess", make_preprocessor(drop_first=False)),  # tree: full one-hot
        ("model", DecisionTreeClassifier(
            criterion="gini",
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
        )),
    ])


def pr_auc(y_true, probs) -> float:
    return float(average_precision_score(y_true, probs))


def gini_from_counts(neg: int, pos: int) -> dict:
    total = neg + pos
    p_neg = neg / total
    p_pos = pos / total
    gini = 1.0 - (p_neg ** 2 + p_pos ** 2)
    return {
        "neg": int(neg),
        "pos": int(pos),
        "total": int(total),
        "p_neg": float(p_neg),
        "p_pos": float(p_pos),
        "gini_manual": float(gini),
    }


def root_gini_from_tree(tree: DecisionTreeClassifier) -> float:
    return float(tree.tree_.impurity[0])


def root_n_node_samples(tree: DecisionTreeClassifier) -> int:
    return int(tree.tree_.n_node_samples[0])


def verify_task12_folds(train: pd.DataFrame) -> list[dict]:
    y = train[TARGET].astype(int)
    folds = materialize_folds(y, make_cv())
    validate_folds(folds, y)
    data = json.loads(TASK12_JSON.read_text(encoding="utf-8"))
    ref = data["folds"]
    assert len(ref) == len(folds) == 5
    for r, f in zip(ref, folds):
        assert r["fold"] == f["fold"]
        assert r["fit_idx"] == f["fit_idx"].tolist()
        assert r["val_idx"] == f["val_idx"].tolist()
        assert r["fit_n"] == f["fit_n"] and r["val_n"] == f["val_n"]
        assert r["fit_neg"] == f["fit_neg"] and r["fit_pos"] == f["fit_pos"]
        assert r["val_neg"] == f["val_neg"] and r["val_pos"] == f["val_pos"]
    return folds


def cv_pr_auc_for_config(train: pd.DataFrame, folds: list[dict], *, max_depth, min_samples_leaf) -> dict:
    y = train[TARGET].astype(int)
    X = train.drop(columns=[TARGET])
    freq = restaurant_frequency_counts(train)
    fold_scores = []
    for fold in folds:
        X_fit, y_fit = X.iloc[fold["fit_idx"]], y.iloc[fold["fit_idx"]]
        X_val, y_val = X.iloc[fold["val_idx"]], y.iloc[fold["val_idx"]]
        pipe = make_tree_pipeline(freq, max_depth=max_depth, min_samples_leaf=min_samples_leaf)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            pipe.fit(X_fit, y_fit)
            probs = pipe.predict_proba(X_val)[:, 1]
        fold_scores.append(pr_auc(y_val, probs))
    return {
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "fold_pr_aucs": [float(x) for x in fold_scores],
        "mean_cv_pr_auc": float(np.mean(fold_scores)),
        "std_cv_pr_auc": float(np.std(fold_scores, ddof=0)),
    }


def select_pruned_config(cv_rows: list[dict]) -> dict:
    # highest mean CV PR-AUC; tie-break smaller max_depth then larger min_samples_leaf
    ranked = sorted(cv_rows, key=lambda r: (-r["mean_cv_pr_auc"], r["max_depth"], -r["min_samples_leaf"]))
    return ranked[0]


def fit_and_measure(pipe: Pipeline, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].astype(int)
    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int)
    pipe.fit(X_train, y_train)
    train_probs = pipe.predict_proba(X_train)[:, 1]
    test_probs = pipe.predict_proba(X_test)[:, 1]
    model = pipe.named_steps["model"]
    return {
        "train_pr_auc": pr_auc(y_train, train_probs),
        "test_pr_auc": pr_auc(y_test, test_probs),
        "actual_depth": int(model.get_depth()),
        "n_nodes": int(model.tree_.node_count),
        "n_leaves": int(model.get_n_leaves()),
        "root_impurity": root_gini_from_tree(model),
        "root_n_node_samples": root_n_node_samples(model),
    }


def export_pruned_rules(pipe: Pipeline) -> dict:
    prep = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]
    feature_names = prep.get_feature_names_out().tolist()
    assert len(feature_names) == model.n_features_in_
    text = export_text(model, feature_names=feature_names, decimals=6, show_weights=True)
    return {"feature_names": feature_names, "rules_text": text}


def explain_root_path(pipe: Pipeline) -> dict:
    prep = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]
    names = prep.get_feature_names_out().tolist()
    tree = model.tree_
    # choose first left-then-right traversal leaf explanation from root's dominant child path
    # We'll explain the actual root split and one concrete path to a leaf.
    # Find a path by following threshold rule: go left while possible, but also capture representative leaf.
    def path_to_leaf(node, conds):
        if tree.children_left[node] == tree.children_right[node]:
            return conds + [f"leaf: class={'cancelled' if np.argmax(tree.value[node][0])==1 else 'not-cancelled'} (samples={int(tree.n_node_samples[node])}, value={tree.value[node][0].astype(int).tolist()})"]
        feat = names[tree.feature[node]]
        thr = float(tree.threshold[node])
        # follow left first
        left = path_to_leaf(tree.children_left[node], conds + [f"{feat} <= {thr:.6f}"])
        return left
    root_feat = names[tree.feature[0]]
    root_thr = float(tree.threshold[0])
    # business interpretation for root split: if it's a numeric scaled feature, recover original threshold when possible
    # The scaler is StandardScaler on numeric pipeline; recover approx original: x_orig = x_scaled * std + mean
    original_note = None
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    num_features = prep.transformers_[0][2]
    if root_feat.startswith("num__"):
        raw = root_feat[len("num__"):]
        if raw in num_features:
            idx = num_features.index(raw)
            mean = float(scaler.mean_[idx])
            scale = float(scaler.scale_[idx])
            original = root_thr * scale + mean
            original_note = {
                "feature": raw,
                "scaled_threshold": root_thr,
                "original_threshold_approx": original,
                "mean": mean,
                "scale": scale,
            }
    example_path = path_to_leaf(0, [])
    return {"root_feature": root_feat, "root_threshold": root_thr, "original_note": original_note, "example_path": example_path}


def run_task13(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    folds = verify_task12_folds(train)
    freq = restaurant_frequency_counts(train)
    y = train[TARGET].astype(int)
    actual_counts = {"neg": int((y==0).sum()), "pos": int((y==1).sum()), "total": int(len(y))}
    assert actual_counts == {"neg": 8942, "pos": 626, "total": 9568}

    # Unrestricted
    unres_pipe = make_tree_pipeline(freq, max_depth=None, min_samples_leaf=1)
    unres = fit_and_measure(unres_pipe, train, test)
    unres["config"] = UNRESTRICTED_CONFIG.copy()
    unres["selected_max_depth"] = None
    unres["min_samples_leaf"] = 1

    # CV for pruned grid (training-only)
    cv_rows = []
    for params in PARAM_GRID:
        cv_rows.append(cv_pr_auc_for_config(train, folds, **params))
    selected = select_pruned_config(cv_rows)

    # Refit selected on full training
    pruned_pipe = make_tree_pipeline(freq, max_depth=selected["max_depth"], min_samples_leaf=selected["min_samples_leaf"])
    pruned = fit_and_measure(pruned_pipe, train, test)
    pruned["config"] = {"criterion": "gini", "max_depth": selected["max_depth"], "min_samples_leaf": selected["min_samples_leaf"], "random_state": 42}
    pruned["selected_max_depth"] = selected["max_depth"]
    pruned["min_samples_leaf"] = selected["min_samples_leaf"]
    pruned["selected_cv_mean_pr_auc"] = selected["mean_cv_pr_auc"]
    assert pruned["actual_depth"] <= 4

    # Manual Gini
    gini = gini_from_counts(actual_counts["neg"], actual_counts["pos"])
    # both root impurities on original unweighted training
    unres_gini_diff = abs(unres["root_impurity"] - gini["gini_manual"])
    pruned_gini_diff = abs(pruned["root_impurity"] - gini["gini_manual"])
    assert unres_gini_diff <= 1e-9
    assert pruned_gini_diff <= 1e-9
    assert unres["root_n_node_samples"] == 9568
    assert pruned["root_n_node_samples"] == 9568

    rules = export_pruned_rules(pruned_pipe)
    root_path = explain_root_path(pruned_pipe)

    unres_gap = unres["train_pr_auc"] - unres["test_pr_auc"]
    pruned_gap = pruned["train_pr_auc"] - pruned["test_pr_auc"]
    gap_change = pruned_gap - unres_gap  # negative means reduced

    # Verify no forbidden columns
    for pipe in [unres_pipe, pruned_pipe]:
        names = " ".join(pipe.named_steps["preprocess"].get_feature_names_out().tolist())
        for bad in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id", "is_value_outlier"]:
            assert bad not in names

    return {
        "actual_counts": actual_counts,
        "gini": gini,
        "unres": unres,
        "pruned": pruned,
        "cv_rows": cv_rows,
        "selected": selected,
        "unres_gap": float(unres_gap),
        "pruned_gap": float(pruned_gap),
        "gap_change": float(gap_change),
        "gap_abs_reduction": float(abs(unres_gap) - abs(pruned_gap)),
        "unres_gini_diff": float(unres_gini_diff),
        "pruned_gini_diff": float(pruned_gini_diff),
        "rules": rules,
        "root_path": root_path,
        "folds_verified_against_task12_json": True,
    }


def _fmt(x: float) -> str:
    return f"{x:.6f}"


def render_task13_section(res: dict) -> str:
    g = res["gini"]
    u = res["unres"]
    p = res["pruned"]
    lines = []
    lines.append("## Task 13 - Interpretable tree and pruning")
    lines.append("")
    lines.append("### Setup")
    lines.append("")
    lines.append("- Frozen Part A split used (`data/train.csv` 9568, `data/test.csv` 2392); target `cancelled` (positive=1). Leak-free 20-feature contract preserved; `refund_issued`/`delivery_time_min`/target/raw IDs-timestamp-audit excluded from transformed inputs.")
    lines.append("- Pipeline: `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` (train-derived frozen frequency dict) -> tree preprocessing (median impute + scale numeric, most-frequent impute + full one-hot `drop=None`, `handle_unknown='ignore'`) -> `DecisionTreeClassifier` (Gini). Preprocessing fitted on fitting data only for CV; refits on full train for final reported trees.")
    lines.append("- Pruning selection used only training data via the same 5 stratified CV folds as Task 12 (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), verified against `experiments/task12_cv_comparison.json`. Test set used only for final reporting after configuration fixed.")
    lines.append("")
    lines.append("### Unrestricted tree (before pruning)")
    lines.append("")
    lines.append("| Setting | Value |")
    lines.append("| --- | --- |")
    lines.append("| Model | `DecisionTreeClassifier(criterion='gini', max_depth=None, min_samples_leaf=1, random_state=42)` |")
    lines.append("| Class weighting / resampling | None |")
    lines.append(f"| Actual depth | {u['actual_depth']} |")
    lines.append(f"| Node count | {u['n_nodes']} |")
    lines.append(f"| Leaf count | {u['n_leaves']} |")
    lines.append(f"| Training PR-AUC | {_fmt(u['train_pr_auc'])} |")
    lines.append(f"| Test PR-AUC | {_fmt(u['test_pr_auc'])} |")
    lines.append("")
    lines.append("### Pruning grid CV (training-only, Task 12 folds)")
    lines.append("")
    lines.append("| max_depth | min_samples_leaf | Mean CV PR-AUC | PR-AUC std (ddof=0) |")
    lines.append("| ---: | ---: | ---: | ---: |")
    for r in res["cv_rows"]:
        lines.append(f"| {r['max_depth']} | {r['min_samples_leaf']} | {_fmt(r['mean_cv_pr_auc'])} | {_fmt(r['std_cv_pr_auc'])} |")
    lines.append("")
    sel = res["selected"]
    lines.append(f"Selected pruned config (highest unrounded mean CV PR-AUC; tie-break smaller max_depth then larger min_samples_leaf): `max_depth={sel['max_depth']}`, `min_samples_leaf={sel['min_samples_leaf']}` (mean CV PR-AUC={_fmt(sel['mean_cv_pr_auc'])}).")
    lines.append("")
    lines.append("### Pruned vs unrestricted comparison (test reported after selection)")
    lines.append("")
    lines.append("| Model | max_depth (config) | min_samples_leaf | Actual depth | Nodes | Leaves | Training PR-AUC | Test PR-AUC | Train-test gap (train-test) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(f"| Unrestricted DT | None | 1 | {u['actual_depth']} | {u['n_nodes']} | {u['n_leaves']} | {_fmt(u['train_pr_auc'])} | {_fmt(u['test_pr_auc'])} | {_fmt(res['unres_gap'])} |")
    lines.append(f"| Pruned DT (selected) | {p['selected_max_depth']} | {p['min_samples_leaf']} | {p['actual_depth']} | {p['n_nodes']} | {p['n_leaves']} | {_fmt(p['train_pr_auc'])} | {_fmt(p['test_pr_auc'])} | {_fmt(res['pruned_gap'])} |")
    lines.append("")
    lines.append(f"Train-test PR-AUC gap change (pruned - unrestricted): {_fmt(res['gap_change'])} (absolute gap reduction {_fmt(res['gap_abs_reduction'])}).")
    if res['gap_abs_reduction'] > 0:
        gap_text = "Pruning reduced the train-test gap (less overfitting)."
    elif res['gap_abs_reduction'] < 0:
        gap_text = "Pruning did not reduce the train-test gap."
    else:
        gap_text = "Pruning left the train-test gap unchanged."
    if p['test_pr_auc'] > u['test_pr_auc']:
        test_text = f"Test PR-AUC improved ({_fmt(u['test_pr_auc'])} -> {_fmt(p['test_pr_auc'])})."
    elif p['test_pr_auc'] < u['test_pr_auc']:
        test_text = f"Test PR-AUC deteriorated ({_fmt(u['test_pr_auc'])} -> {_fmt(p['test_pr_auc'])})."
    else:
        test_text = "Test PR-AUC was unchanged."
    lines.append(f"{gap_text} {test_text} The pruned configuration was fixed by CV before test evaluation; test results did not change the selected tree.")
    lines.append("")
    lines.append("### Manual root Gini impurity (original training class counts)")
    lines.append("")
    lines.append(f"Training class counts (verified): negative={g['neg']}, positive={g['pos']}, total={g['total']}.")
    lines.append("")
    lines.append("Formula: `gini = 1 - sum(p_i^2) = 1 - (p_neg^2 + p_pos^2)`")
    lines.append("")
    lines.append(f"- `p_neg = {g['neg']}/{g['total']} = {g['p_neg']:.12f}`")
    lines.append(f"- `p_pos = {g['pos']}/{g['total']} = {g['p_pos']:.12f}`")
    lines.append(f"- Manual Gini = {g['gini_manual']:.12f}")
    lines.append("")
    lines.append("| Tree | Root samples | Manual Gini | sklearn root impurity (`tree_.impurity[0]`) | Absolute difference | <= 1e-9 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
    lines.append(f"| Unrestricted | {u['root_n_node_samples']} | {g['gini_manual']:.12f} | {u['root_impurity']:.12f} | {res['unres_gini_diff']:.12e} | {'PASS' if res['unres_gini_diff']<=1e-9 else 'FAIL'} |")
    lines.append(f"| Pruned | {p['root_n_node_samples']} | {g['gini_manual']:.12f} | {p['root_impurity']:.12f} | {res['pruned_gini_diff']:.12e} | {'PASS' if res['pruned_gini_diff']<=1e-9 else 'FAIL'} |")
    lines.append("")
    lines.append("Printed assertion result (both trees): PASS (|manual-library| <= 1e-9). Both root nodes cover all 9568 original training observations.")
    lines.append("")
    lines.append("### Pruned tree rules (complete; depth <= 4)")
    lines.append("")
    lines.append("```text")
    lines.append(res["rules"]["rules_text"].rstrip())
    lines.append("```")
    lines.append("")
    lines.append("### Business interpretation (root path example)")
    lines.append("")
    rp = res["root_path"]
    note = rp["original_note"]
    if note:
        lines.append(f"Root split uses transformed feature `{rp['root_feature']}` (scaled). Threshold {rp['root_threshold']:.6f} in scaled units corresponds approximately to original `{note['feature']}` = {note['original_threshold_approx']:.3f} (using train-fit scaler mean={note['mean']:.6f}, scale={note['scale']:.6f}); this is an approximate original-unit translation, not a raw-data split.")
    else:
        lines.append(f"Root split uses `{rp['root_feature']}` at threshold {rp['root_threshold']:.6f} (transformed feature space).")
    lines.append("")
    lines.append("Example root-to-leaf path (actual exported path): " + " -> ".join(f"`{s}`" for s in rp["example_path"][:6]) + (" -> ..." if len(rp["example_path"])>6 else ""))
    lines.append("")
    lines.append("Business reading: the tree first separates orders by the root condition above; orders satisfying the left-branch conditions follow the shown path to a leaf whose class is the majority class in that training leaf. This gives an auditable rule, but it is a coarse surrogate for the probability model and should be used for explanation/triage rather than as a calibrated risk score.")
    lines.append("")
    lines.append("### Notes")
    lines.append("")
    lines.append("- Task 12 selected classifier remains unchanged: `A_logreg_default` (see `experiments/task12_cv_comparison.json`); this decision tree is an interpretable baseline/comparison only.")
    lines.append("- No decision tree was saved as the official cancellation model; no threshold tuning/SHAP performed here.")
    lines.append("")
    lines.append("### Reproducibility (Task 13)")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_cancel_decision_tree.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_cancel_decision_tree.py")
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


def upsert_task13_report(report_path: Path, res: dict) -> None:
    marker = "## Task 13 - Interpretable tree and pruning"
    section = render_task13_section(res)
    text = report_path.read_text(encoding="utf-8") if report_path.exists() else "# Part B Stage 2 - Cancellation-risk classifier\n"
    if marker in text:
        text = _replace_task_section(text, marker, section)
    else:
        text = text.rstrip() + "\n\n" + section
    report_path.write_text(text, encoding="utf-8")


def verify_report(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    required = [
        "## Task 13 - Interpretable tree and pruning",
        "DecisionTreeClassifier(criterion='gini', max_depth=None, min_samples_leaf=1, random_state=42)",
        "experiments/task12_cv_comparison.json",
        "Manual root Gini impurity",
        "tree_.impurity[0]",
        "PASS (|manual-library| <= 1e-9)",
        "Pruned tree rules (complete; depth <= 4)",
        "Task 12 selected classifier remains unchanged",
        "A_logreg_default",
    ]
    missing = [m for m in required if m not in text]
    assert not missing, missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-write-report", action="store_true")
    args = parser.parse_args()

    train, test = load_data()
    res = run_task13(train, test)

    print("=== Part B Stage 2 Task 13: decision tree + pruning ===")
    print(f"train={len(train)} test={len(test)} counts={res['actual_counts']}")
    print(f"manual_gini={res['gini']['gini_manual']:.12f}")
    for name in ['unres','pruned']:
        r=res[name]
        print(f"[{name}] depth={r['actual_depth']} nodes={r['n_nodes']} leaves={r['n_leaves']} train_pr_auc={r['train_pr_auc']:.12f} test_pr_auc={r['test_pr_auc']:.12f} root_impurity={r['root_impurity']:.12f} root_n={r['root_n_node_samples']}")
    print(f"gini_diff_unres={res['unres_gini_diff']:.12e} gini_diff_pruned={res['pruned_gini_diff']:.12e}")
    print("cv_grid:")
    for r in res['cv_rows']:
        print(r)
    print(f"selected={res['selected']}")
    print(f"gap_unres={res['unres_gap']:.12f} gap_pruned={res['pruned_gap']:.12f} gap_change={res['gap_change']:.12f}")
    print("root_path:")
    print(res['root_path'])
    print("RULES_START")
    print(res['rules']['rules_text'])
    print("RULES_END")

    if not args.no_write_report:
        upsert_task13_report(args.report_path, res)
        verify_report(args.report_path)
        print(f"report_updated={args.report_path}")
        print("report_verification=PASSED")


if __name__ == "__main__":
    main()

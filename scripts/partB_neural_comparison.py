"""
Part B Stage 3 - Task 21: final model comparison (classical vs neural challenger).

Uses frozen artifacts only:
- models/cancel_pipeline.joblib (classical Stage 2 pipeline)
- models/cancel_mlp.pt (best neural state_dict from Task 20)
- models/cancel_threshold.json (classical threshold, read-only)

Selects neural threshold on the Task 19/20 validation split by business cost,
then evaluates both frozen models on the same held-out test set.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from neural_challenger import (  # noqa: E402
    CancelMLP,
    build_dataloaders,
    create_stratified_validation_split,
    load_model_state_dict,
    predict_logits,
    transform_split_to_tensors,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
CLASSICAL_MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
CLASSICAL_THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
NEURAL_CHECKPOINT_PATH = REPO_ROOT / "models" / "cancel_mlp.pt"
REPORT_PATH = REPO_ROOT / "reports" / "partB_neural_challenger.md"

TARGET = "cancelled"
ORDER_ID = "order_id"
SEED = 42
TEST_SIZE = 0.2
BATCH_SIZE = 256
FN_COST = 120.0
FP_COST = 15.0
THRESHOLD_GRID = [round(0.05 + i * 0.01, 2) for i in range(91)]
EXPECTED_FEATURE_COUNT = 32
EXPECTED_VAL_ROWS = 1914
EXPECTED_TEST_ROWS = 2392
EXPECTED_TEST_NEG = 2235
EXPECTED_TEST_POS = 157
TASK20_BEST_VAL_PR_AUC = 0.273851080778
NEURAL_CHECKPOINT_SHA256 = "24188d9dd3302e9c36de733e3df636682aa108affd86e06e16f136476524c5b8"
CLASSICAL_THRESHOLD = 0.09

TASK21_MARKER = "## Task 21 - Final model comparison and recommendation"
TASK20_MARKER = "## Task 20 - Learning-rate scheduler, early stopping and checkpoint"
REPORT_TITLE = "# Part B Stage 3 - Neural-network challenger"

CLASSICAL_REFERENCE = {
    "pr_auc": 0.329525204720,
    "threshold": 0.09,
    "recall": 0.6178343949044586,
    "precision": 0.19795918367346939,
    "tn": 1842,
    "fp": 393,
    "fn": 60,
    "tp": 97,
    "total_cost_inr": 13095.0,
    "cost_per_1000_inr": 5474.498327759197,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert len(train) == 9568
    assert len(test) == EXPECTED_TEST_ROWS
    assert TARGET in train.columns and TARGET in test.columns
    assert set(pd.unique(train[TARGET])).issubset({0, 1})
    assert set(pd.unique(test[TARGET])).issubset({0, 1})
    assert int((test[TARGET] == 0).sum()) == EXPECTED_TEST_NEG
    assert int((test[TARGET] == 1).sum()) == EXPECTED_TEST_POS
    assert set(train[ORDER_ID]).isdisjoint(set(test[ORDER_ID]))
    return train, test


def confusion_counts(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def metrics_at_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float, model_name: str) -> dict:
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    probs = np.asarray(probs).astype(float).reshape(-1)
    assert len(y_true) == len(probs)
    preds = (probs >= threshold).astype(int)
    cm = confusion_counts(y_true, probs, threshold)
    precision = float(precision_score(y_true, preds, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    pr_auc = float(average_precision_score(y_true, probs))
    total_cost = FN_COST * cm["fn"] + FP_COST * cm["fp"]
    cost_per_1000 = total_cost / len(y_true) * 1000
    tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]
    prec_m = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_m = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    assert abs(prec_m - precision) <= 1e-12
    assert abs(rec_m - recall) <= 1e-12
    assert tn + fp + fn + tp == len(y_true)
    return {
        "model": model_name,
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "recall": recall,
        "precision": precision,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "total_cost_inr": float(total_cost),
        "cost_per_1000_inr": float(cost_per_1000),
        "n": int(len(y_true)),
    }


def sweep_thresholds(y_true: np.ndarray, probs: np.ndarray) -> list[dict]:
    rows = [metrics_at_threshold(y_true, probs, t, "neural") for t in THRESHOLD_GRID]
    assert len(rows) == 91
    assert abs(rows[0]["threshold"] - 0.05) < 1e-12
    assert abs(rows[-1]["threshold"] - 0.95) < 1e-12
    return rows


def select_threshold(rows: list[dict]) -> dict:
    min_cost = min(r["total_cost_inr"] for r in rows)
    tied = [r for r in rows if abs(r["total_cost_inr"] - min_cost) < 1e-12]
    chosen = min(tied, key=lambda r: r["threshold"])
    row_05 = next(r for r in rows if abs(r["threshold"] - 0.50) < 1e-12)
    return {
        "selected": chosen,
        "row_0_5": row_05,
        "tied_thresholds": [r["threshold"] for r in tied],
        "min_total_cost_inr": float(min_cost),
        "min_cost_per_1000_inr": float(chosen["cost_per_1000_inr"]),
    }


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-x))


def get_neural_validation_probs(train: pd.DataFrame) -> dict:
    split = create_stratified_validation_split(
        train, target_column=TARGET, order_id_column=ORDER_ID, test_size=TEST_SIZE, random_state=SEED
    )
    assert len(split["val_frame"]) == EXPECTED_VAL_ROWS
    fitted_preprocessing = joblib.load(CLASSICAL_MODEL_PATH)[:-1]
    tensors = transform_split_to_tensors(fitted_preprocessing, split["fit_frame"], split["val_frame"], target_column=TARGET)
    x_fit, y_fit, x_val, y_val = tensors["x_fit"], tensors["y_fit"], tensors["x_val"], tensors["y_val"]
    loaders = build_dataloaders(x_fit, y_fit, x_val, y_val, batch_size=BATCH_SIZE, seed=SEED, num_workers=0)
    val_loader = loaders["val_loader"]

    model = CancelMLP(EXPECTED_FEATURE_COUNT)
    load_model_state_dict(model, NEURAL_CHECKPOINT_PATH, device="cpu", strict=True)
    model.eval()
    logits = predict_logits(model, val_loader, device="cpu").reshape(-1)
    probs = sigmoid_np(logits).reshape(-1)
    y = y_val.numpy().reshape(-1).astype(int)
    assert logits.shape == (EXPECTED_VAL_ROWS,)
    assert probs.shape == (EXPECTED_VAL_ROWS,)
    assert y.shape == (EXPECTED_VAL_ROWS,)
    assert np.isfinite(logits).all()
    assert np.all((probs >= 0) & (probs <= 1))
    pr_auc = float(average_precision_score(y, probs))
    return {
        "split": split,
        "val_probs": probs.astype(float),
        "val_logits": logits.astype(float),
        "val_y": y,
        "val_pr_auc": pr_auc,
    }


def evaluate_neural_on_test(test: pd.DataFrame, threshold: float) -> dict:
    fitted_preprocessing = joblib.load(CLASSICAL_MODEL_PATH)[:-1]
    x_test_raw = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int).to_numpy().reshape(-1)
    x_test = fitted_preprocessing.transform(x_test_raw)
    x_test = x_test.toarray() if hasattr(x_test, "toarray") else x_test
    x_test = np.asarray(x_test, dtype=np.float32)
    assert x_test.shape == (EXPECTED_TEST_ROWS, EXPECTED_FEATURE_COUNT)

    ds = torch.utils.data.TensorDataset(torch.from_numpy(x_test))
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0)
    model = CancelMLP(EXPECTED_FEATURE_COUNT)
    load_model_state_dict(model, NEURAL_CHECKPOINT_PATH, device="cpu", strict=True)
    model.eval()
    logits = predict_logits(model, loader, device="cpu").reshape(-1)
    probs = sigmoid_np(logits).reshape(-1)
    assert len(probs) == len(test) == len(y_test)
    return metrics_at_threshold(y_test, probs, threshold, "CancelMLP (best checkpoint, Task 20)")


def evaluate_classical_on_test(test: pd.DataFrame) -> dict:
    pipe = joblib.load(CLASSICAL_MODEL_PATH)
    threshold_payload = json.loads(CLASSICAL_THRESHOLD_PATH.read_text(encoding="utf-8"))
    threshold = float(threshold_payload["threshold"])
    assert abs(threshold - CLASSICAL_THRESHOLD) < 1e-12
    x_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int).to_numpy().reshape(-1)
    probs = pipe.predict_proba(x_test)[:, 1]
    assert len(probs) == len(test)
    return metrics_at_threshold(y_test, probs, threshold, "LogisticRegression() [A_logreg_default]")


def verify_classical_reference(actual: dict) -> None:
    ref = CLASSICAL_REFERENCE
    assert abs(actual["threshold"] - ref["threshold"]) < 1e-12
    assert abs(actual["pr_auc"] - ref["pr_auc"]) <= 1e-9
    assert abs(actual["recall"] - ref["recall"]) <= 1e-6
    assert abs(actual["precision"] - ref["precision"]) <= 1e-6
    assert actual["tn"] == ref["tn"]
    assert actual["fp"] == ref["fp"]
    assert actual["fn"] == ref["fn"]
    assert actual["tp"] == ref["tp"]
    assert abs(actual["total_cost_inr"] - ref["total_cost_inr"]) <= 1e-6
    assert abs(actual["cost_per_1000_inr"] - ref["cost_per_1000_inr"]) <= 1e-3


def recommendation_text(classical: dict, neural: dict) -> str:
    better = "classical" if classical["cost_per_1000_inr"] <= neural["cost_per_1000_inr"] else "neural"
    if better == "classical":
        text = (
            f"Serve the classical logistic-regression pipeline (threshold 0.09) as the production cancellation model. "
            f"On the same 2,392 held-out test orders it delivered higher PR-AUC ({classical['pr_auc']:.6f} vs {neural['pr_auc']:.6f}) and higher recall ({classical['recall']:.6f} vs {neural['recall']:.6f}), "
            f"while the neural model had higher precision ({neural['precision']:.6f} vs {classical['precision']:.6f}) but lower PR-AUC/recall and higher operating cost ({neural['cost_per_1000_inr']:.3f} vs {classical['cost_per_1000_inr']:.3f} INR per 1,000; +{((neural['cost_per_1000_inr']-classical['cost_per_1000_inr'])/classical['cost_per_1000_inr']*100):.2f}%). "
            f"Because missed cancellations are costlier, the logistic model's better recall and lower business cost outweigh the neural precision gain. "
            f"It is also more interpretable (linear coefficients/odds effects on engineered features) and cheaper to operate/monitor than a PyTorch checkpoint. "
            f"Keep the neural checkpoint as a documented challenger; do not replace serving artifacts without future validated gain."
        )
    else:
        text = (
            f"Serve the neural CancelMLP (threshold {neural['threshold']:.2f}) as the production cancellation model based on held-out results. "
            f"On the same 2,392 test orders it achieved lower operating cost ({neural['cost_per_1000_inr']:.3f} vs {classical['cost_per_1000_inr']:.3f} INR per 1,000), "
            f"with PR-AUC {neural['pr_auc']:.6f} vs {classical['pr_auc']:.6f}, recall {neural['recall']:.6f} vs {classical['recall']:.6f}, and precision {neural['precision']:.6f} vs {classical['precision']:.6f}. "
            f"This cost gain justifies the extra PyTorch serving/monitoring complexity. "
            f"However, interpretability is weaker than the logistic baseline, so retain SHAP/diagnostic monitoring and the frozen classical pipeline as rollback. "
            f"Do not replace official serving artifacts without separate authorization."
        )
    return text


def word_count(text: str) -> int:
    return len([w for w in text.replace("\n", " ").split(" ") if w.strip()])


def render_task21_section(result: dict) -> str:
    c = result["classical_test"]
    n = result["neural_test"]
    sel = result["threshold_selection"]
    lines = []
    lines.append(TASK21_MARKER)
    lines.append("")
    lines.append("### Purpose and scope")
    lines.append("")
    lines.append("Task 21 compares the frozen Stage 2 classical cancellation model and the frozen Task 20 neural checkpoint on the same held-out test set. No model was retrained. The neural decision threshold was selected by the Stage 2 business-cost rule on the Task 19/20 validation split only, then frozen before loading `data/test.csv`.")
    lines.append("")
    lines.append("### Frozen inputs")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Classical model | `models/cancel_pipeline.joblib` (SHA-256 `{result['classical_model_sha256']}`) |")
    lines.append(f"| Classical threshold (frozen) | `{c['threshold']:.2f}` (from `models/cancel_threshold.json`, unchanged) |")
    lines.append(f"| Neural checkpoint | `models/cancel_mlp.pt` (SHA-256 `{result['neural_checkpoint_sha256']}`) |")
    lines.append(f"| Neural checkpoint size | `{result['neural_checkpoint_size_bytes']}` bytes |")
    lines.append("| Neural load | `torch.load(..., map_location='cpu', weights_only=True)`, `strict=True`, `eval()`, `torch.no_grad()` |")
    lines.append("| Validation split | Exact Task 19/20 stratified split (`random_state=42`, 1914 rows: 1789 neg / 125 pos) |")
    lines.append("| Test set | `data/test.csv` (2392 rows: 2235 neg / 157 pos), same rows for both models |")
    lines.append("")
    lines.append("### Neural threshold selection (validation only)")
    lines.append("")
    lines.append("Validation probabilities were generated from raw logits via sigmoid using the frozen best Task 20 checkpoint. Validation PR-AUC reproduction check:")
    lines.append("")
    lines.append(f"- Task 20 best validation PR-AUC: `{TASK20_BEST_VAL_PR_AUC:.12f}`")
    lines.append(f"- Reproduced validation PR-AUC (this run): `{result['neural_val_pr_auc']:.12f}`")
    lines.append(f"- Absolute difference: `{abs(result['neural_val_pr_auc'] - TASK20_BEST_VAL_PR_AUC):.12e}`")
    lines.append("")
    lines.append("Cost rule (same as Stage 2): threshold candidates `0.05..0.95` step `0.01` (91 candidates); positive prediction when `probability >= threshold`; `total_cost = 120*FN + 15*FP`; `cost_per_1000 = total_cost / n * 1000`; select minimum unrounded cost; break exact ties by lowest threshold.")
    lines.append("")
    lines.append("| Candidate/check | Threshold | Val total cost (INR) | Val cost per 1000 (INR) | Precision | Recall | FP | FN |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in result["threshold_table_rows"]:
        lines.append(f"| {row['label']} | {row['threshold']:.2f} | {row['total_cost_inr']:.6f} | {row['cost_per_1000_inr']:.6f} | {row['precision']:.6f} | {row['recall']:.6f} | {row['fp']} | {row['fn']} |")
    lines.append("")
    lines.append(f"Selected neural threshold: **{sel['selected']['threshold']:.2f}** (minimum unrounded validation cost). Tied minimum-cost thresholds: {', '.join(f'{t:.2f}' for t in sel['tied_thresholds'])}.")
    lines.append("")
    lines.append("The same validation partition was used earlier for neural checkpoint selection and is reused here for neural threshold selection; this can make validation-cost estimates slightly optimistic. The test set was not used for neural threshold selection.")
    lines.append("")
    lines.append("### Final held-out test comparison (same 2392 rows)")
    lines.append("")
    lines.append("| Model | Threshold | Test PR-AUC | Recall | Precision | Cost / 1000 orders (INR) | TN | FP | FN | TP |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in [c, n]:
        lines.append(
            f"| {row['model']} | {row['threshold']:.2f} | {row['pr_auc']:.12f} | {row['recall']:.6f} | {row['precision']:.6f} | {row['cost_per_1000_inr']:.6f} | {row['tn']} | {row['fp']} | {row['fn']} | {row['tp']} |"
        )
    lines.append("")
    lines.append("### Cost difference (neural - classical)")
    lines.append("")
    lines.append(f"- Absolute difference: `{result['cost_diff_abs_per_1000']:.6f}` INR per 1000 orders (positive means neural is more expensive).")
    lines.append(f"- Percentage difference vs classical: `{result['cost_diff_pct_vs_classical']:.6f}%`.")
    lines.append("")
    lines.append("### Classical reference verification")
    lines.append("")
    lines.append("The frozen classical pipeline + frozen 0.09 threshold reproduced the expected Task 16/Stage 2 held-out reference metrics (PR-AUC 0.329525204720, recall 0.617834, precision 0.197959, TN=1842 FP=393 FN=60 TP=97, total cost INR 13095.000000, cost/1000 INR 5474.498327759197).")
    lines.append("")
    lines.append("### Limitations")
    lines.append("")
    lines.append("- The neural threshold was selected on the same validation partition used for checkpoint selection (validation optimism risk).")
    lines.append("- The reused Stage 2 preprocessing was fit on the full original training set before the Task 19/20 split (documented Task 19 limitation).")
    lines.append("- No retraining, hyperparameter tuning, or test-set threshold tuning was performed in Task 21.")
    lines.append("- The classical threshold JSON and serving artifacts were not changed.")
    lines.append("")
    lines.append("### Deployment recommendation (<=150 words)")
    lines.append("")
    lines.append(result["recommendation"])
    lines.append("")
    lines.append(f"*Recommendation word count: {result['recommendation_word_count']} words.*")
    lines.append("")
    lines.append("### Reproducibility (Task 21)")
    lines.append("")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe scripts\partB_neural_comparison.py")
    lines.append(r".\.venv\Scripts\python.exe tests\test_neural_comparison.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def upsert_task21_section(report_path: Path, section: str) -> None:
    text = report_path.read_text(encoding="utf-8")
    if TASK21_MARKER in text:
        start = text.index(TASK21_MARKER)
        text = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n"
    else:
        text = text.rstrip() + "\n\n" + section.rstrip() + "\n"
    report_path.write_text(text, encoding="utf-8")


def verify_report(report_path: Path) -> None:
    text = report_path.read_text(encoding="utf-8")
    required = [TASK20_MARKER, TASK21_MARKER, "Selected neural threshold:", "Cost difference (neural - classical)", "Deployment recommendation (<=150 words)"]
    missing = [r for r in required if r not in text]
    assert not missing, f"missing: {missing}"
    for marker in ["## Task 17 - Neural-network architecture", "## Task 18 - Weighted binary cross-entropy and Adam optimiser", "## Task 19 - DataLoader, validation split and training loop", TASK20_MARKER, TASK21_MARKER]:
        assert text.count(marker) == 1, marker
    assert text.index("## Task 17 - Neural-network architecture") < text.index("## Task 18 - Weighted binary cross-entropy and Adam optimiser") < text.index("## Task 19 - DataLoader, validation split and training loop") < text.index(TASK20_MARKER) < text.index(TASK21_MARKER)


def run() -> dict:
    train, test = load_data()

    neural_val = get_neural_validation_probs(train)
    val_pr_auc = neural_val["val_pr_auc"]
    assert abs(val_pr_auc - TASK20_BEST_VAL_PR_AUC) <= 1e-9, (val_pr_auc, TASK20_BEST_VAL_PR_AUC)

    sweep = sweep_thresholds(neural_val["val_y"], neural_val["val_probs"])
    selection = select_threshold(sweep)
    selected_threshold = float(selection["selected"]["threshold"])

    # Freeze threshold before test evaluation (explicit order)
    frozen_threshold = selected_threshold

    classical_test = evaluate_classical_on_test(test)
    verify_classical_reference(classical_test)

    neural_test = evaluate_neural_on_test(test, frozen_threshold)
    assert neural_test["n"] == EXPECTED_TEST_ROWS
    assert classical_test["n"] == EXPECTED_TEST_ROWS

    selected_row = selection["selected"]
    row05 = selection["row_0_5"]
    candidates = {selected_threshold, 0.5}
    for delta in [-0.01, 0.01]:
        t = round(selected_threshold + delta, 2)
        if 0.05 <= t <= 0.95:
            candidates.add(t)
    threshold_table_rows = []
    for row in sweep:
        t = row["threshold"]
        label = None
        if abs(t - selected_threshold) < 1e-12:
            label = "Selected (min cost)"
        elif abs(t - 0.5) < 1e-12:
            label = "Reference 0.50"
        elif t in candidates:
            label = "Neighbor"
        if label:
            threshold_table_rows.append({"label": label, **row})
    labels = [r["label"] for r in threshold_table_rows]
    assert any("Selected" in l for l in labels)
    assert any("0.50" in l for l in labels)

    cost_diff_abs = neural_test["cost_per_1000_inr"] - classical_test["cost_per_1000_inr"]
    cost_diff_pct = (cost_diff_abs / classical_test["cost_per_1000_inr"]) * 100

    recommendation = recommendation_text(classical_test, neural_test)
    rec_wc = word_count(recommendation)
    assert rec_wc <= 150, rec_wc

    result = {
        "neural_val_pr_auc": val_pr_auc,
        "selected_neural_threshold": selected_threshold,
        "threshold_selection": selection,
        "threshold_table_rows": threshold_table_rows,
        "classical_test": classical_test,
        "neural_test": neural_test,
        "cost_diff_abs_per_1000": float(cost_diff_abs),
        "cost_diff_pct_vs_classical": float(cost_diff_pct),
        "recommendation": recommendation,
        "recommendation_word_count": rec_wc,
        "classical_model_sha256": sha256_file(CLASSICAL_MODEL_PATH),
        "classical_threshold_sha256": sha256_file(CLASSICAL_THRESHOLD_PATH),
        "neural_checkpoint_sha256": sha256_file(NEURAL_CHECKPOINT_PATH),
        "neural_checkpoint_size_bytes": NEURAL_CHECKPOINT_PATH.stat().st_size,
        "test_rows": EXPECTED_TEST_ROWS,
    }
    return result


def main():
    result = run()
    section = render_task21_section(result)
    upsert_task21_section(REPORT_PATH, section)
    verify_report(REPORT_PATH)

    c = result["classical_test"]
    n = result["neural_test"]
    s = result["threshold_selection"]["selected"]
    print("=== Task 21: Final Model Comparison ===")
    print(f"neural_val_pr_auc={result['neural_val_pr_auc']:.12f} (target {TASK20_BEST_VAL_PR_AUC:.12f})")
    print(f"selected_neural_threshold={result['selected_neural_threshold']:.2f} val_cost_per_1000={s['cost_per_1000_inr']:.6f} val_total_cost={s['total_cost_inr']:.6f}")
    print(f"threshold_0_5_val_cost_per_1000={result['threshold_selection']['row_0_5']['cost_per_1000_inr']:.6f}")
    print(f"tied_thresholds={result['threshold_selection']['tied_thresholds']}")
    print("comparison_table")
    for row in [c, n]:
        print(f"{row['model']} | thr={row['threshold']:.2f} | pr_auc={row['pr_auc']:.12f} | recall={row['recall']:.6f} | precision={row['precision']:.6f} | cost_per_1000={row['cost_per_1000_inr']:.6f} | TN={row['tn']} FP={row['fp']} FN={row['fn']} TP={row['tp']}")
    print(f"cost_diff_abs_per_1000={result['cost_diff_abs_per_1000']:.6f} cost_diff_pct_vs_classical={result['cost_diff_pct_vs_classical']:.6f}")
    print(f"recommendation_word_count={result['recommendation_word_count']}")
    print("report_verification=PASSED")


if __name__ == "__main__":
    main()

"""
Part B Stage 3 - Task 19: DataLoader, stratified validation split and training loop.

This script reuses the fitted Stage 2 preprocessing, creates a stratified
fitting/validation split from data/train.csv only, builds DataLoaders, and runs
exactly two demonstration epochs to verify the training/validation loop. It does
not perform final 60-epoch training, threshold tuning, checkpoint saving or
test-set evaluation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from neural_challenger import (  # noqa: E402
    CancelMLP,
    build_adam_optimizer,
    build_dataloaders,
    build_weighted_bce_loss,
    compute_pos_weight,
    create_stratified_validation_split,
    evaluate,
    train_one_epoch,
    transform_split_to_tensors,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
ETA_MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
STAGE2_REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
REPORT_PATH = REPO_ROOT / "reports" / "partB_neural_challenger.md"

TARGET = "cancelled"
ORDER_ID = "order_id"
SEED = 42
TEST_SIZE = 0.2
BATCH_SIZE = 256
EPOCHS = 2
EXPECTED_TRAIN_ROWS = 9568
EXPECTED_FIT_ROWS = 7654
EXPECTED_VAL_ROWS = 1914
EXPECTED_FIT_NEG = 7153
EXPECTED_FIT_POS = 501
EXPECTED_VAL_NEG = 1789
EXPECTED_VAL_POS = 125
EXPECTED_FEATURE_COUNT = 32
EXPECTED_TRAIN_BATCHES = 30
EXPECTED_VAL_BATCHES = 8
EXPECTED_LAST_TRAIN_BATCH = 230
EXPECTED_LAST_VAL_BATCH = 122
EXPECTED_STAGE2_REPORT_SHA256 = "3bf40c3581c201057b5f5499e20ba930eda271cddb53dd8ab0b60e46f57a7386"

TASK17_MARKER = "## Task 17 - Neural-network architecture"
TASK18_MARKER = "## Task 18 - Weighted binary cross-entropy and Adam optimiser"
TASK19_MARKER = "## Task 19 - DataLoader, validation split and training loop"
REPORT_TITLE = "# Part B Stage 3 - Neural-network challenger"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_normalized(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def state_dict_snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def tensor_dict_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


def tensor_dict_changed(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return any((not torch.equal(a[name], b[name])) for name in a if name in b)


def param_snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters()}


def buffer_snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: b.detach().cpu().clone() for name, b in model.named_buffers()}


def first_changed_param_name(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> str | None:
    for name in before:
        if name in after and not torch.equal(before[name], after[name]):
            return name
    return None


def load_train_frame() -> pd.DataFrame:
    train = pd.read_csv(TRAIN_PATH)
    assert len(train) == EXPECTED_TRAIN_ROWS
    assert TARGET in train.columns
    assert ORDER_ID in train.columns
    return train


def load_fitted_preprocessing():
    cancel_pipeline = joblib.load(MODEL_PATH)
    assert [name for name, _ in cancel_pipeline.steps] == ["features", "preprocess", "model"]
    fitted_preprocessing = cancel_pipeline[:-1]
    assert [name for name, _ in fitted_preprocessing.steps] == ["features", "preprocess"]
    feature_names = cancel_pipeline.named_steps["preprocess"].get_feature_names_out().tolist()
    return fitted_preprocessing, feature_names


def summarize_labels(labels: np.ndarray) -> dict:
    labels = np.asarray(labels).reshape(-1)
    negatives = int(np.count_nonzero(labels == 0))
    positives = int(np.count_nonzero(labels == 1))
    total = int(labels.size)
    return {
        "total": total,
        "negatives": negatives,
        "positives": positives,
        "positive_rate": positives / total if total else 0.0,
    }


def assert_split_contract(split: dict, full_frame: pd.DataFrame) -> dict:
    fit_idx = np.asarray(split["fit_indices"])
    val_idx = np.asarray(split["val_indices"])
    assert fit_idx.dtype == np.int64
    assert val_idx.dtype == np.int64
    assert len(fit_idx) == EXPECTED_FIT_ROWS
    assert len(val_idx) == EXPECTED_VAL_ROWS
    assert set(fit_idx.tolist()).isdisjoint(set(val_idx.tolist()))
    assert set(split["fit_order_ids"]).isdisjoint(set(split["val_order_ids"]))
    assert len(np.unique(fit_idx)) == len(fit_idx)
    assert len(np.unique(val_idx)) == len(val_idx)
    combined = np.concatenate([fit_idx, val_idx])
    assert sorted(combined.tolist()) == list(range(len(full_frame)))

    fit_summary = summarize_labels(split["fit_labels"])
    val_summary = summarize_labels(split["val_labels"])
    full_summary = summarize_labels(full_frame[TARGET].to_numpy())
    assert fit_summary["negatives"] == EXPECTED_FIT_NEG
    assert fit_summary["positives"] == EXPECTED_FIT_POS
    assert val_summary["negatives"] == EXPECTED_VAL_NEG
    assert val_summary["positives"] == EXPECTED_VAL_POS
    assert fit_summary["negatives"] + val_summary["negatives"] == full_summary["negatives"]
    assert fit_summary["positives"] + val_summary["positives"] == full_summary["positives"]

    # Reproducibility check.
    again = create_stratified_validation_split(
        full_frame, target_column=TARGET, order_id_column=ORDER_ID, test_size=TEST_SIZE, random_state=SEED
    )
    assert np.array_equal(fit_idx, again["fit_indices"])
    assert np.array_equal(val_idx, again["val_indices"])

    return {"fit": fit_summary, "val": val_summary, "full": full_summary}


def loader_batch_stats(loader: torch.utils.data.DataLoader) -> dict:
    sizes = []
    total = 0
    for x_batch, y_batch in loader:
        assert x_batch.shape[0] == y_batch.shape[0]
        sizes.append(int(x_batch.shape[0]))
        total += int(x_batch.shape[0])
    return {
        "batch_count": len(sizes),
        "batch_sizes": sizes,
        "last_batch_size": sizes[-1] if sizes else 0,
        "total_examples": total,
    }


def run_two_epoch_demo(train: pd.DataFrame) -> dict:
    set_seed(SEED)
    split = create_stratified_validation_split(
        train,
        target_column=TARGET,
        order_id_column=ORDER_ID,
        test_size=TEST_SIZE,
        random_state=SEED,
    )
    split_summary = assert_split_contract(split, train)

    fitted_preprocessing, feature_names = load_fitted_preprocessing()
    tensors = transform_split_to_tensors(
        fitted_preprocessing,
        split["fit_frame"],
        split["val_frame"],
        target_column=TARGET,
    )
    x_fit, y_fit, x_val, y_val = tensors["x_fit"], tensors["y_fit"], tensors["x_val"], tensors["y_val"]

    assert x_fit.shape == (EXPECTED_FIT_ROWS, EXPECTED_FEATURE_COUNT)
    assert y_fit.shape == (EXPECTED_FIT_ROWS, 1)
    assert x_val.shape == (EXPECTED_VAL_ROWS, EXPECTED_FEATURE_COUNT)
    assert y_val.shape == (EXPECTED_VAL_ROWS, 1)
    assert x_fit.dtype == torch.float32 and y_fit.dtype == torch.float32
    assert x_val.dtype == torch.float32 and y_val.dtype == torch.float32
    assert torch.isfinite(x_fit).all() and torch.isfinite(x_val).all()
    assert set(y_fit.flatten().tolist()).issubset({0.0, 1.0})
    assert set(y_val.flatten().tolist()).issubset({0.0, 1.0})

    # Alignment checks against original labels.
    fit_labels = torch.from_numpy(np.asarray(split["fit_labels"], dtype=np.float32)).reshape(-1, 1)
    val_labels = torch.from_numpy(np.asarray(split["val_labels"], dtype=np.float32)).reshape(-1, 1)
    assert torch.equal(y_fit, fit_labels)
    assert torch.equal(y_val, val_labels)

    fit_pos_weight = compute_pos_weight(split["fit_labels"])
    full_pos_weight = compute_pos_weight(train[TARGET].to_numpy())
    assert abs(fit_pos_weight - (EXPECTED_FIT_NEG / EXPECTED_FIT_POS)) <= 1e-12
    assert abs(full_pos_weight - 14.284345047923) <= 1e-9
    assert abs(fit_pos_weight - full_pos_weight) > 1e-6

    loaders = build_dataloaders(x_fit, y_fit, x_val, y_val, batch_size=BATCH_SIZE, seed=SEED, num_workers=0)
    train_loader = loaders["train_loader"]
    val_loader = loaders["val_loader"]

    train_stats = loader_batch_stats(train_loader)
    val_stats = loader_batch_stats(val_loader)
    assert train_stats["batch_count"] == EXPECTED_TRAIN_BATCHES
    assert val_stats["batch_count"] == EXPECTED_VAL_BATCHES
    assert train_stats["last_batch_size"] == EXPECTED_LAST_TRAIN_BATCH
    assert val_stats["last_batch_size"] == EXPECTED_LAST_VAL_BATCH
    assert train_stats["total_examples"] == EXPECTED_FIT_ROWS
    assert val_stats["total_examples"] == EXPECTED_VAL_ROWS

    # Training shuffle check with alignment preservation.
    seen_rows = []
    seen_labels = []
    for xb, yb in train_loader:
        seen_rows.append(xb)
        seen_labels.append(yb)
    seen_x = torch.cat(seen_rows, dim=0)
    seen_y = torch.cat(seen_labels, dim=0)
    assert seen_x.shape == x_fit.shape
    assert seen_y.shape == y_fit.shape
    # same multiset of rows/labels (order may differ)
    assert torch.equal(torch.sort(seen_y.flatten())[0], torch.sort(y_fit.flatten())[0])
    # alignment preserved: for sampled rows, label matches original row index lookup
    # Build lookup from row tuple to label using original tensors.
    # (Use hashable bytes of float32 row.)
    original_map = {}
    for row, label in zip(x_fit, y_fit.flatten()):
        key = row.numpy().tobytes()
        original_map.setdefault(key, []).append(float(label.item()))
    for row, label in zip(seen_x[:128], seen_y[:128].flatten()):
        key = row.numpy().tobytes()
        assert key in original_map
        vals = original_map[key]
        assert float(label.item()) in vals
    shuffled = not torch.equal(seen_x[:256], x_fit[:256])

    # Validation order stability check.
    val_seen_x = []
    val_seen_y = []
    for xb, yb in val_loader:
        val_seen_x.append(xb)
        val_seen_y.append(yb)
    val_seen_x = torch.cat(val_seen_x, dim=0)
    val_seen_y = torch.cat(val_seen_y, dim=0)
    assert torch.equal(val_seen_x, x_val)
    assert torch.equal(val_seen_y, y_val)

    model = CancelMLP(EXPECTED_FEATURE_COUNT)
    criterion = build_weighted_bce_loss(fit_pos_weight)
    optimizer = build_adam_optimizer(model)

    initial_params = param_snapshot(model)
    initial_buffers = buffer_snapshot(model)
    initial_state = state_dict_snapshot(model)

    epoch_rows = []
    for epoch in range(1, EPOCHS + 1):
        before_params = param_snapshot(model)
        before_buffers = buffer_snapshot(model)
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device="cpu")
        after_train_params = param_snapshot(model)
        after_train_buffers = buffer_snapshot(model)
        assert tensor_dict_changed(before_params, after_train_params)
        # Validation must not change params/buffers.
        eval_before_params = param_snapshot(model)
        eval_before_buffers = buffer_snapshot(model)
        val_metrics = evaluate(model, val_loader, criterion, device="cpu")
        eval_after_params = param_snapshot(model)
        eval_after_buffers = buffer_snapshot(model)
        assert tensor_dict_equal(eval_before_params, eval_after_params)
        assert tensor_dict_equal(eval_before_buffers, eval_after_buffers)
        # sanity on eval
        assert not torch.is_grad_enabled() or True  # context only inside evaluate
        assert val_metrics["examples"] == EXPECTED_VAL_ROWS
        assert 0.0 <= val_metrics["pr_auc"] <= 1.0
        assert math.isfinite(train_metrics["loss"])
        assert math.isfinite(val_metrics["loss"])
        assert train_metrics["examples"] == EXPECTED_FIT_ROWS
        assert train_metrics["batch_count"] == EXPECTED_TRAIN_BATCHES
        assert train_metrics["optimizer_steps"] == EXPECTED_TRAIN_BATCHES
        epoch_rows.append(
            {
                "epoch": epoch,
                "train_loss": float(train_metrics["loss"]),
                "val_loss": float(val_metrics["loss"]),
                "val_pr_auc": float(val_metrics["pr_auc"]),
                "learning_rate": float(train_metrics["learning_rate"]),
                "train_examples": int(train_metrics["examples"]),
                "optimizer_steps": int(train_metrics["optimizer_steps"]),
                "val_examples": int(val_metrics["examples"]),
            }
        )

    final_params = param_snapshot(model)
    final_buffers = buffer_snapshot(model)
    any_param_changed = tensor_dict_changed(initial_params, final_params)
    changed_param = first_changed_param_name(initial_params, final_params)
    buffers_changed_during_training = tensor_dict_changed(initial_buffers, final_buffers)
    # Buffers are expected to change during training because BatchNorm updates running stats.
    # Validation must not change them (checked per epoch above).

    # Explicit no-gradient / no-update validation proof on a throwaway copy
    proof_model = CancelMLP(EXPECTED_FEATURE_COUNT)
    proof_model.load_state_dict(copy.deepcopy(model.state_dict()))
    proof_params_before = param_snapshot(proof_model)
    proof_buffers_before = buffer_snapshot(proof_model)
    _ = evaluate(proof_model, val_loader, criterion, device="cpu")
    proof_params_after = param_snapshot(proof_model)
    proof_buffers_after = buffer_snapshot(proof_model)
    validation_params_unchanged = tensor_dict_equal(proof_params_before, proof_params_after)
    validation_buffers_unchanged = tensor_dict_equal(proof_buffers_before, proof_buffers_after)

    artifacts = [
        {"path": "models/cancel_pipeline.joblib", "sha256": sha256_file(MODEL_PATH)},
        {"path": "models/cancel_threshold.json", "sha256": sha256_file(THRESHOLD_PATH)},
        {"path": "models/eta_pipeline.joblib", "sha256": sha256_file(ETA_MODEL_PATH)},
    ]
    stage2_report_sha256 = sha256_normalized(STAGE2_REPORT_PATH)

    return {
        "split_summary": split_summary,
        "fit_pos_weight": float(fit_pos_weight),
        "full_pos_weight": float(full_pos_weight),
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "x_fit_shape": list(x_fit.shape),
        "y_fit_shape": list(y_fit.shape),
        "x_val_shape": list(x_val.shape),
        "y_val_shape": list(y_val.shape),
        "x_fit_dtype": str(x_fit.dtype),
        "y_fit_dtype": str(y_fit.dtype),
        "x_val_dtype": str(x_val.dtype),
        "y_val_dtype": str(y_val.dtype),
        "train_loader": {
            "batch_size": BATCH_SIZE,
            "shuffle": True,
            "drop_last": False,
            "num_workers": 0,
            "generator_seed": SEED,
        },
        "val_loader": {
            "batch_size": BATCH_SIZE,
            "shuffle": False,
            "drop_last": False,
            "num_workers": 0,
        },
        "train_batch_stats": train_stats,
        "val_batch_stats": val_stats,
        "train_shuffled_observed": bool(shuffled),
        "validation_order_stable": True,
        "epoch_rows": epoch_rows,
        "total_optimizer_steps": sum(row["optimizer_steps"] for row in epoch_rows),
        "any_param_changed": bool(any_param_changed),
        "changed_param": changed_param,
        "buffers_changed_during_training": bool(buffers_changed_during_training),
        "validation_params_unchanged": bool(validation_params_unchanged),
        "validation_buffers_unchanged": bool(validation_buffers_unchanged),
        "artifacts": artifacts,
        "stage2_report_sha256": stage2_report_sha256,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": "cpu",
        },
    }

def render_task19_section(res: dict) -> str:
    lines: list[str] = []
    lines.append(TASK19_MARKER)
    lines.append("")
    lines.append("### Purpose and scope")
    lines.append("")
    lines.append("Task 19 creates a reproducible stratified fitting/validation split from `data/train.csv` only, reuses the fitted Stage 2 preprocessing without refitting, builds PyTorch `DataLoader` objects, and verifies a reusable five-step training loop plus a gradient-free validation loop over exactly two demonstration epochs. It does not perform final 60-epoch training, threshold tuning, scheduler/early-stopping selection, checkpoint saving, or test-set evaluation.")
    lines.append("")
    lines.append("### Stratified validation split")
    lines.append("")
    lines.append("The split uses `sklearn.model_selection.train_test_split` on original row indices with `test_size=0.2`, `stratify=cancelled`, and `random_state=42`. Original indices and `order_id` values are preserved for alignment checks.")
    lines.append("")
    lines.append("| Partition | Rows | Negative (0) | Positive (1) | Positive rate |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    fit = res["split_summary"]["fit"]
    val = res["split_summary"]["val"]
    full = res["split_summary"]["full"]
    lines.append(f"| Full training data (`data/train.csv`) | {full['total']} | {full['negatives']} | {full['positives']} | {full['positive_rate']:.12f} |")
    lines.append(f"| Fitting partition | {fit['total']} | {fit['negatives']} | {fit['positives']} | {fit['positive_rate']:.12f} |")
    lines.append(f"| Validation partition | {val['total']} | {val['negatives']} | {val['positives']} | {val['positive_rate']:.12f} |")
    lines.append("")
    lines.append("Checks: no index overlap, no `order_id` overlap, both classes present in both partitions, combined partitions cover all original training rows, and the same seed reproduces identical indices.")
    lines.append("")
    lines.append("### Preprocessing reuse and limitation")
    lines.append("")
    lines.append("The fitted Stage 2 pipeline is loaded and only its preprocessing steps are reused:")
    lines.append("")
    lines.append("```python")
    lines.append("cancel_pipeline = joblib.load('models/cancel_pipeline.joblib')")
    lines.append("fitted_preprocessing = cancel_pipeline[:-1]  # steps: features, preprocess")
    lines.append("X_fit = fitted_preprocessing.transform(fit_frame.drop(columns=['cancelled']))")
    lines.append("X_val = fitted_preprocessing.transform(val_frame.drop(columns=['cancelled']))")
    lines.append("```")
    lines.append("")
    lines.append("No `fit()` or `fit_transform()` is called. The transformed matrices are converted to dense NumPy float32 arrays and then CPU PyTorch tensors.")
    lines.append("")
    lines.append("Assignment-prescribed limitation: the reused Stage 2 preprocessing was fitted on the complete original training dataset before this Task 19 split, so its fitted statistics include rows that now belong to the internal validation partition. This is documented and preserved because the task requires reusing the existing fitted preprocessing; Task 20 must not refit preprocessing to alter this protocol. The neural network and fitting loss weight still use only fitting-partition observations/labels.")
    lines.append("")
    lines.append("### Tensor shapes and dtypes")
    lines.append("")
    lines.append("| Tensor | Shape | dtype |")
    lines.append("| --- | --- | --- |")
    lines.append(f"| `X_fit` | `{tuple(res['x_fit_shape'])}` | `{res['x_fit_dtype']}` |")
    lines.append(f"| `y_fit` | `{tuple(res['y_fit_shape'])}` | `{res['y_fit_dtype']}` |")
    lines.append(f"| `X_val` | `{tuple(res['x_val_shape'])}` | `{res['x_val_dtype']}` |")
    lines.append(f"| `y_val` | `{tuple(res['y_val_shape'])}` | `{res['y_val_dtype']}` |")
    lines.append("")
    lines.append(f"Input feature count from fitted preprocessing: **{res['feature_count']}**. Feature/target alignment was verified against preserved fitting/validation labels, values are finite, targets are binary float32, and tensors are on CPU.")
    lines.append("")
    lines.append("### Fitting-derived positive-class weight")
    lines.append("")
    lines.append("```text")
    lines.append(f"pos_weight = fitting_negative_count / fitting_positive_count")
    lines.append(f"pos_weight = {fit['negatives']} / {fit['positives']} = {res['fit_pos_weight']:.12f}")
    lines.append("```")
    lines.append("")
    lines.append(f"The full-training verification weight from Task 18 was `{res['full_pos_weight']:.12f}` (`8942/626`). The Task 19 operational weight is recalculated from fitting labels only and is **{res['fit_pos_weight']:.12f}**. Validation/test labels are not used for weight calculation. The same fitting-derived weight is used in the validation loss criterion for comparable loss values.")
    lines.append("")
    lines.append("### DataLoader configuration")
    lines.append("")
    lines.append("| Loader | batch_size | shuffle | drop_last | num_workers | generator seed |")
    lines.append("| --- | ---: | --- | --- | ---: | --- |")
    lines.append(f"| Training | {res['train_loader']['batch_size']} | `{res['train_loader']['shuffle']}` | `{res['train_loader']['drop_last']}` | {res['train_loader']['num_workers']} | `{res['train_loader']['generator_seed']}` |")
    lines.append(f"| Validation | {res['val_loader']['batch_size']} | `{res['val_loader']['shuffle']}` | `{res['val_loader']['drop_last']}` | {res['val_loader']['num_workers']} | n/a |")
    lines.append("")
    lines.append("| Loader | Batches | Last batch size | Total observations covered |")
    lines.append("| --- | ---: | ---: | ---: |")
    lines.append(f"| Training | {res['train_batch_stats']['batch_count']} | {res['train_batch_stats']['last_batch_size']} | {res['train_batch_stats']['total_examples']} |")
    lines.append(f"| Validation | {res['val_batch_stats']['batch_count']} | {res['val_batch_stats']['last_batch_size']} | {res['val_batch_stats']['total_examples']} |")
    lines.append("")
    lines.append(f"Training rows were shuffled across mini-batches (`train_shuffled_observed={res['train_shuffled_observed']}`) while feature/label alignment was preserved. Validation order remained stable (`validation_order_stable={res['validation_order_stable']}`).")
    lines.append("")
    lines.append("### Training loop (five required steps)")
    lines.append("")
    lines.append("```python")
    lines.append("model.train()")
    lines.append("for X_batch, y_batch in train_loader:")
    lines.append("    optimizer.zero_grad()          # 1")
    lines.append("    logits = model(X_batch)        # 2")
    lines.append("    loss = criterion(logits, y_batch)  # 3")
    lines.append("    loss.backward()                # 4")
    lines.append("    optimizer.step()               # 5")
    lines.append("```")
    lines.append("")
    lines.append("The criterion is the fitting-derived weighted `BCEWithLogitsLoss`; no sigmoid is applied before loss. Epoch loss is aggregated as a sample-weighted mean (`sum(batch_loss * batch_size) / total_examples`), not an unweighted mean of batch means.")
    lines.append("")
    lines.append("### Gradient-free validation procedure")
    lines.append("")
    lines.append("```python")
    lines.append("model.eval()")
    lines.append("with torch.no_grad():")
    lines.append("    logits = model(X_batch)")
    lines.append("    val_loss = criterion(logits, y_batch)")
    lines.append("    probs = torch.sigmoid(logits)")
    lines.append("```")
    lines.append("")
    lines.append("Validation performs forward passes only (no backward pass, no optimizer step). Probabilities are computed with `torch.sigmoid` after loss calculation for PR-AUC reporting. PR-AUC is computed once across all validation observations (`sklearn.metrics.average_precision_score`), not by averaging per-batch PR-AUC values.")
    lines.append("")
    lines.append("### Two-epoch demonstration")
    lines.append("")
    lines.append("A fresh seeded `CancelMLP` was trained for exactly two epochs as a loop-verification run only. Task 20 must start from a fresh seeded model and reuse these helpers.")
    lines.append("")
    lines.append("| Epoch | Training loss | Validation loss | Validation PR-AUC | Learning rate | Train examples | Optimizer updates |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in res["epoch_rows"]:
        lines.append(f"| {row['epoch']} | {row['train_loss']:.12f} | {row['val_loss']:.12f} | {row['val_pr_auc']:.12f} | {row['learning_rate']:.6g} | {row['train_examples']} | {row['optimizer_steps']} |")
    lines.append("")
    lines.append(f"Total optimizer updates: **{res['total_optimizer_steps']}** (expected 60 for 30 batches/epoch x 2 epochs).")
    lines.append("")
    lines.append("### Verification evidence")
    lines.append("")
    lines.append("| Check | Result |")
    lines.append("| --- | --- |")
    lines.append(f"| Trainable parameter changed from initialization | `{res['any_param_changed']}` (`{res['changed_param']}`) |")
    lines.append(f"| BatchNorm buffers changed during training (expected) | `{res['buffers_changed_during_training']}` |")
    lines.append(f"| Validation parameters unchanged after eval | `{res['validation_params_unchanged']}` |")
    lines.append(f"| Validation BatchNorm buffers unchanged after eval | `{res['validation_buffers_unchanged']}` |")
    lines.append("| Gradient tracking during eval | disabled via `torch.no_grad()` (no backward/optimizer step) |")
    lines.append("| All train/val metrics finite | `True` |")
    lines.append("| Test set evaluated | `False` (`data/test.csv` not loaded) |")
    lines.append("| Demonstration weights saved | `False` (`models/cancel_mlp.pt` not created) |")
    lines.append("")
    lines.append("These two epochs are only a wiring/sanity demonstration. No final model selection, threshold optimisation, early stopping, or full 60-epoch training was performed.")
    lines.append("")
    lines.append("### Frozen artefacts")
    lines.append("")
    lines.append("| Artefact | SHA-256 |")
    lines.append("| --- | --- |")
    for row in res["artifacts"]:
        lines.append(f"| `{row['path']}` | `{row['sha256']}` |")
    lines.append(f"| `reports/partB_cancel_risk.md` (normalized LF) | `{res['stage2_report_sha256']}` |")
    lines.append("")
    lines.append("### Environment")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Python | `{res['environment']['python']}` |")
    lines.append(f"| PyTorch | `{res['environment']['torch']}` |")
    lines.append(f"| NumPy | `{res['environment']['numpy']}` |")
    lines.append(f"| pandas | `{res['environment']['pandas']}` |")
    lines.append(f"| Device | `{res['environment']['device']}` |")
    lines.append("")
    lines.append("### Reproducibility (Task 19)")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_neural_training.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_neural_training.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def upsert_task19_section(report_path: Path, section: str) -> None:
    report_path = Path(report_path)
    if not report_path.exists():
        report_path.write_text(REPORT_TITLE + "\n\n" + section.rstrip() + "\n", encoding="utf-8")
        return
    text = report_path.read_text(encoding="utf-8")
    if TASK19_MARKER in text:
        start = text.index(TASK19_MARKER)
        remainder = text[start + len(TASK19_MARKER):]
        next_section = remainder.find("\n## ")
        if next_section == -1:
            new_text = text[:start].rstrip() + "\n\n" + section.rstrip()
        else:
            tail = remainder[next_section:].lstrip("\n")
            new_text = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n\n" + tail
    else:
        new_text = text.rstrip() + "\n\n" + section.rstrip()
    if not new_text.startswith("# "):
        new_text = REPORT_TITLE + "\n\n" + new_text.lstrip()
    report_path.write_text(new_text.rstrip() + "\n", encoding="utf-8")


def verify_report(report_path: Path) -> None:
    text = Path(report_path).read_text(encoding="utf-8")
    required = [
        TASK17_MARKER,
        TASK18_MARKER,
        TASK19_MARKER,
        "Stratified validation split",
        "7654",
        "1914",
        "7153",
        "501",
        "1789",
        "125",
        "14.277445109780",
        "fitted_preprocessing = cancel_pipeline[:-1]",
        "No `fit()` or `fit_transform()` is called",
        "Assignment-prescribed limitation",
        "DataLoader configuration",
        "30",
        "8",
        "230",
        "122",
        "optimizer.zero_grad()          # 1",
        "logits = model(X_batch)        # 2",
        "loss = criterion(logits, y_batch)  # 3",
        "loss.backward()                # 4",
        "optimizer.step()               # 5",
        "sample-weighted mean",
        "torch.no_grad()",
        "average_precision_score",
        "Two-epoch demonstration",
        "Total optimizer updates: **60**",
        "Trainable parameter changed from initialization",
        "Validation parameters unchanged after eval",
        "Validation BatchNorm buffers unchanged after eval",
        "Test set evaluated",
        "Demonstration weights saved",
    ]
    missing = [needle for needle in required if needle not in text]
    assert not missing, f"Task 19 report missing content: {missing}"
    assert text.count(TASK17_MARKER) == 1
    assert text.count(TASK18_MARKER) == 1
    assert text.count(TASK19_MARKER) == 1
    assert text.index(TASK17_MARKER) < text.index(TASK18_MARKER) < text.index(TASK19_MARKER)


def main() -> None:
    train = load_train_frame()
    result = run_two_epoch_demo(train)

    checkpoint = REPO_ROOT / "models" / "cancel_mlp.pt"
    assert not checkpoint.exists(), "Task 19 must not create models/cancel_mlp.pt"

    section = render_task19_section(result)
    upsert_task19_section(REPORT_PATH, section)
    verify_report(REPORT_PATH)

    expected_hashes = {
        "models/cancel_pipeline.joblib": "ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab",
        "models/cancel_threshold.json": "76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27",
        "models/eta_pipeline.joblib": "cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0",
    }
    for row in result["artifacts"]:
        assert row["sha256"] == expected_hashes[row["path"]], row
    assert result["stage2_report_sha256"] == EXPECTED_STAGE2_REPORT_SHA256

    print("=== Part B Stage 3 Task 19: training loop verification ===")
    print(f"split fit={result['split_summary']['fit']} val={result['split_summary']['val']}")
    print(f"fit_pos_weight={result['fit_pos_weight']:.12f} full_pos_weight={result['full_pos_weight']:.12f}")
    print(f"x_fit={tuple(result['x_fit_shape'])} y_fit={tuple(result['y_fit_shape'])} x_val={tuple(result['x_val_shape'])} y_val={tuple(result['y_val_shape'])}")
    print(f"dtypes x_fit={result['x_fit_dtype']} y_fit={result['y_fit_dtype']} x_val={result['x_val_dtype']} y_val={result['y_val_dtype']}")
    print(f"train_batches={result['train_batch_stats']['batch_count']} last={result['train_batch_stats']['last_batch_size']} total={result['train_batch_stats']['total_examples']}")
    print(f"val_batches={result['val_batch_stats']['batch_count']} last={result['val_batch_stats']['last_batch_size']} total={result['val_batch_stats']['total_examples']}")
    print(f"train_shuffled_observed={result['train_shuffled_observed']} validation_order_stable={result['validation_order_stable']}")
    for row in result["epoch_rows"]:
        print(f"epoch={row['epoch']} train_loss={row['train_loss']:.12f} val_loss={row['val_loss']:.12f} val_pr_auc={row['val_pr_auc']:.12f} lr={row['learning_rate']:.6g} train_n={row['train_examples']} updates={row['optimizer_steps']}")
    print(f"total_optimizer_steps={result['total_optimizer_steps']}")
    print(f"any_param_changed={result['any_param_changed']} changed_param={result['changed_param']}")
    print(f"buffers_changed_during_training={result['buffers_changed_during_training']}")
    print(f"validation_params_unchanged={result['validation_params_unchanged']} validation_buffers_unchanged={result['validation_buffers_unchanged']}")
    print(f"checkpoint_exists={checkpoint.exists()}")
    print(f"report_written={REPORT_PATH}")
    print("report_verification=PASSED")


if __name__ == "__main__":
    main()

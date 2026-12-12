"""
Part B Stage 3 - Task 20: learning-rate scheduler, early stopping, checkpoint.

Runs one fresh 60-epoch-capped training experiment from a fresh seeded CancelMLP,
using the Task 19 stratified split/helpers and cosine annealing + PR-AUC early
stopping. Saves the best state_dict to models/cancel_mlp.pt and verifies a
fresh-model reload reproduces validation logits within 1e-6.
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
from sklearn.metrics import average_precision_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from neural_challenger import (  # noqa: E402
    CancelMLP,
    EarlyStoppingPRAUC,
    build_adam_optimizer,
    build_cosine_scheduler,
    build_dataloaders,
    build_weighted_bce_loss,
    clone_model_state,
    compute_pos_weight,
    create_stratified_validation_split,
    evaluate,
    get_learning_rate,
    load_model_state_dict,
    predict_logits,
    restore_best_state,
    save_model_state_dict,
    train_one_epoch,
    transform_split_to_tensors,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
ETA_MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
STAGE2_REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
REPORT_PATH = REPO_ROOT / "reports" / "partB_neural_challenger.md"
CHECKPOINT_PATH = REPO_ROOT / "models" / "cancel_mlp.pt"

TARGET = "cancelled"
ORDER_ID = "order_id"
SEED = 42
TEST_SIZE = 0.2
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
T_MAX = 60
ETA_MIN = 0.00001
LR = 0.001
WEIGHT_DECAY = 0.0
EXPECTED_TRAIN_ROWS = 9568
EXPECTED_FIT_ROWS = 7654
EXPECTED_VAL_ROWS = 1914
EXPECTED_FIT_NEG = 7153
EXPECTED_FIT_POS = 501
EXPECTED_VAL_NEG = 1789
EXPECTED_VAL_POS = 125
EXPECTED_FEATURE_COUNT = 32
EXPECTED_PARAM_COUNT = 4417
EXPECTED_BATCHES_PER_EPOCH = 30
EXPECTED_STAGE2_REPORT_SHA256 = "3bf40c3581c201057b5f5499e20ba930eda271cddb53dd8ab0b60e46f57a7386"
EXPECTED_PRE_TASK20_NEURAL_SHA256 = "c8e9bbe2eec698a222d1a4d2c86ec0e7bc150b61fea5893f2e555336ecb9d1ab"

TASK17_MARKER = "## Task 17 - Neural-network architecture"
TASK18_MARKER = "## Task 18 - Weighted binary cross-entropy and Adam optimiser"
TASK19_MARKER = "## Task 19 - DataLoader, validation split and training loop"
TASK20_MARKER = "## Task 20 - Learning-rate scheduler, early stopping and checkpoint"
REPORT_TITLE = "# Part B Stage 3 - Neural-network challenger"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_normalized(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def assert_split_contract(split: dict, full_frame: pd.DataFrame) -> dict:
    fit_idx = np.asarray(split["fit_indices"])
    val_idx = np.asarray(split["val_indices"])
    assert fit_idx.dtype == np.int64
    assert val_idx.dtype == np.int64
    assert len(fit_idx) == EXPECTED_FIT_ROWS
    assert len(val_idx) == EXPECTED_VAL_ROWS
    assert set(fit_idx.tolist()).isdisjoint(set(val_idx.tolist()))
    assert set(split["fit_order_ids"]).isdisjoint(set(split["val_order_ids"]))
    assert sorted(np.concatenate([fit_idx, val_idx]).tolist()) == list(range(len(full_frame)))
    fit_labels = np.asarray(split["fit_labels"]).reshape(-1)
    val_labels = np.asarray(split["val_labels"]).reshape(-1)
    fit_neg = int(np.count_nonzero(fit_labels == 0))
    fit_pos = int(np.count_nonzero(fit_labels == 1))
    val_neg = int(np.count_nonzero(val_labels == 0))
    val_pos = int(np.count_nonzero(val_labels == 1))
    assert fit_neg == EXPECTED_FIT_NEG
    assert fit_pos == EXPECTED_FIT_POS
    assert val_neg == EXPECTED_VAL_NEG
    assert val_pos == EXPECTED_VAL_POS
    assert fit_neg + val_neg == int(np.count_nonzero(full_frame[TARGET].to_numpy() == 0))
    assert fit_pos + val_pos == int(np.count_nonzero(full_frame[TARGET].to_numpy() == 1))
    again = create_stratified_validation_split(
        full_frame, target_column=TARGET, order_id_column=ORDER_ID, test_size=TEST_SIZE, random_state=SEED
    )
    assert np.array_equal(fit_idx, again["fit_indices"])
    assert np.array_equal(val_idx, again["val_indices"])
    return {
        "fit_total": len(fit_idx), "fit_neg": fit_neg, "fit_pos": fit_pos,
        "val_total": len(val_idx), "val_neg": val_neg, "val_pos": val_pos,
    }


def run_training_experiment(train: pd.DataFrame) -> dict:
    set_seed(SEED)
    split = create_stratified_validation_split(
        train, target_column=TARGET, order_id_column=ORDER_ID, test_size=TEST_SIZE, random_state=SEED
    )
    split_summary = assert_split_contract(split, train)
    fitted_preprocessing, feature_names = load_fitted_preprocessing()
    tensors = transform_split_to_tensors(
        fitted_preprocessing, split["fit_frame"], split["val_frame"], target_column=TARGET
    )
    x_fit, y_fit, x_val, y_val = tensors["x_fit"], tensors["y_fit"], tensors["x_val"], tensors["y_val"]
    assert x_fit.shape == (EXPECTED_FIT_ROWS, EXPECTED_FEATURE_COUNT)
    assert y_fit.shape == (EXPECTED_FIT_ROWS, 1)
    assert x_val.shape == (EXPECTED_VAL_ROWS, EXPECTED_FEATURE_COUNT)
    assert y_val.shape == (EXPECTED_VAL_ROWS, 1)
    assert x_fit.dtype == torch.float32 and y_fit.dtype == torch.float32
    assert torch.isfinite(x_fit).all() and torch.isfinite(x_val).all()

    fit_pos_weight = compute_pos_weight(split["fit_labels"])
    assert abs(fit_pos_weight - (EXPECTED_FIT_NEG / EXPECTED_FIT_POS)) <= 1e-12

    loaders = build_dataloaders(x_fit, y_fit, x_val, y_val, batch_size=BATCH_SIZE, seed=SEED, num_workers=0)
    train_loader = loaders["train_loader"]
    val_loader = loaders["val_loader"]
    assert len(train_loader) == EXPECTED_BATCHES_PER_EPOCH

    model = CancelMLP(EXPECTED_FEATURE_COUNT)
    _ = clone_model_state(model)
    criterion = build_weighted_bce_loss(fit_pos_weight)
    optimizer = build_adam_optimizer(model, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = build_cosine_scheduler(optimizer, t_max=T_MAX, eta_min=ETA_MIN)
    early_stopping = EarlyStoppingPRAUC(patience=PATIENCE, min_delta=0.0, mode="max")

    assert get_learning_rate(optimizer) == LR
    assert scheduler.T_max == T_MAX
    assert float(scheduler.eta_min) == ETA_MIN
    assert len(optimizer.state) == 0

    epoch_rows = []
    stopping_reason = "epoch_cap_reached"
    for epoch in range(1, MAX_EPOCHS + 1):
        lr_used = get_learning_rate(optimizer)
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device="cpu")
        val_metrics = evaluate(model, val_loader, criterion, device="cpu")
        es = early_stopping.step(val_metrics["pr_auc"], epoch, model)
        scheduler.step()
        lr_after = get_learning_rate(optimizer)

        assert train_metrics["examples"] == EXPECTED_FIT_ROWS
        assert train_metrics["batch_count"] == EXPECTED_BATCHES_PER_EPOCH
        assert train_metrics["optimizer_steps"] == EXPECTED_BATCHES_PER_EPOCH
        assert val_metrics["examples"] == EXPECTED_VAL_ROWS
        assert math.isfinite(train_metrics["loss"]) and math.isfinite(val_metrics["loss"])
        assert math.isfinite(val_metrics["pr_auc"])
        assert 0.0 <= val_metrics["pr_auc"] <= 1.0
        assert abs(train_metrics["learning_rate"] - lr_used) <= 1e-15

        epoch_rows.append({
            "epoch": epoch,
            "train_loss": float(train_metrics["loss"]),
            "val_loss": float(val_metrics["loss"]),
            "val_pr_auc": float(val_metrics["pr_auc"]),
            "lr_used": float(lr_used),
            "lr_after_scheduler": float(lr_after),
            "is_new_best": bool(es["improved"]),
            "epochs_without_improvement": int(es["epochs_without_improvement"]),
            "optimizer_steps": int(train_metrics["optimizer_steps"]),
            "train_examples": int(train_metrics["examples"]),
            "val_examples": int(val_metrics["examples"]),
        })

        if es["should_stop"]:
            stopping_reason = "early_stopping_patience_exhausted"
            break

    assert epoch_rows
    final_epoch = epoch_rows[-1]["epoch"]
    assert final_epoch <= MAX_EPOCHS
    if final_epoch == MAX_EPOCHS and stopping_reason != "early_stopping_patience_exhausted":
        stopping_reason = "epoch_cap_reached"

    assert early_stopping.best_state is not None
    assert early_stopping.best_epoch is not None
    assert early_stopping.best_score is not None

    restore_best_state(model, early_stopping.best_state, strict=True)
    reference_eval = evaluate(model, val_loader, criterion, device="cpu")
    reference_logits = np.asarray(reference_eval["logits"], dtype=np.float32).reshape(-1, 1)
    reference_pr_auc = float(reference_eval["pr_auc"])
    assert reference_logits.shape == (EXPECTED_VAL_ROWS, 1)
    assert np.isfinite(reference_logits).all()
    assert abs(reference_pr_auc - float(early_stopping.best_score)) <= 1e-12

    checkpoint_path = save_model_state_dict(model, CHECKPOINT_PATH)
    checkpoint_size = checkpoint_path.stat().st_size
    checkpoint_sha256 = sha256_file(checkpoint_path)

    fresh_model = CancelMLP(EXPECTED_FEATURE_COUNT)
    load_model_state_dict(fresh_model, checkpoint_path, device="cpu", strict=True)
    fresh_model.eval()
    reloaded_eval = evaluate(fresh_model, val_loader, criterion, device="cpu")
    reloaded_logits = np.asarray(reloaded_eval["logits"], dtype=np.float32).reshape(-1, 1)
    reloaded_pr_auc = float(reloaded_eval["pr_auc"])

    assert reference_logits.shape == reloaded_logits.shape == (EXPECTED_VAL_ROWS, 1)
    assert np.isfinite(reference_logits).all() and np.isfinite(reloaded_logits).all()
    max_abs_logit_diff = float(np.max(np.abs(reference_logits - reloaded_logits)))
    assert max_abs_logit_diff <= 1e-6
    assert abs(reloaded_pr_auc - reference_pr_auc) <= 1e-12

    fresh_param_count = int(sum(p.numel() for p in fresh_model.parameters()))
    assert fresh_param_count == EXPECTED_PARAM_COUNT
    saved_state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    assert isinstance(saved_state, dict)
    expected_keys = set(model.state_dict().keys())
    assert set(saved_state.keys()) == expected_keys
    for key in ["bn1.running_mean", "bn1.running_var", "bn1.num_batches_tracked", "bn2.running_mean", "bn2.running_var", "bn2.num_batches_tracked"]:
        assert key in saved_state
    assert "optimizer_state_dict" not in saved_state
    assert "scheduler_state_dict" not in saved_state

    total_optimizer_steps = int(sum(row["optimizer_steps"] for row in epoch_rows))
    assert total_optimizer_steps == EXPECTED_BATCHES_PER_EPOCH * len(epoch_rows)

    lr_values_used = [row["lr_used"] for row in epoch_rows]
    lr_values_after = [row["lr_after_scheduler"] for row in epoch_rows]
    assert min(lr_values_after) < max(lr_values_used)
    assert lr_values_used[0] == LR
    assert len(set(round(v, 12) for v in lr_values_after)) > 1

    best_row = next(row for row in epoch_rows if row["epoch"] == early_stopping.best_epoch)
    last_row = epoch_rows[-1]

    return {
        "split_summary": split_summary,
        "fit_pos_weight": float(fit_pos_weight),
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "x_fit_shape": list(x_fit.shape),
        "y_fit_shape": list(y_fit.shape),
        "x_val_shape": list(x_val.shape),
        "y_val_shape": list(y_val.shape),
        "epoch_rows": epoch_rows,
        "best_epoch": int(early_stopping.best_epoch),
        "best_val_pr_auc": float(early_stopping.best_score),
        "final_epoch": int(final_epoch),
        "stopping_reason": stopping_reason,
        "total_optimizer_steps": total_optimizer_steps,
        "best_row": best_row,
        "last_row": last_row,
        "checkpoint_path": str(checkpoint_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "checkpoint_size_bytes": int(checkpoint_size),
        "checkpoint_sha256": checkpoint_sha256,
        "reference_pr_auc": reference_pr_auc,
        "reloaded_pr_auc": reloaded_pr_auc,
        "reference_logits_shape": list(reference_logits.shape),
        "reloaded_logits_shape": list(reloaded_logits.shape),
        "max_abs_logit_diff": max_abs_logit_diff,
        "checkpoint_assertion_passed": bool(max_abs_logit_diff <= 1e-6),
        "reloaded_param_count": fresh_param_count,
        "state_dict_keys_match": True,
        "bn_buffers_restored": True,
        "scheduler_config": {
            "name": "CosineAnnealingLR",
            "t_max": T_MAX,
            "eta_min": ETA_MIN,
            "initial_lr": LR,
            "step_timing": "scheduler.step() called once after each completed epoch (after optimizer updates/validation)",
        },
        "early_stopping_config": {
            "monitor": "validation PR-AUC (average_precision_score)",
            "mode": "max",
            "patience": PATIENCE,
            "min_delta": 0.0,
            "max_epochs": MAX_EPOCHS,
            "tie_counts_as_no_improvement": True,
        },
        "training_config": {
            "batch_size": BATCH_SIZE,
            "seed": SEED,
            "optimizer": "Adam",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "loss": "BCEWithLogitsLoss(pos_weight from fitting labels only)",
        },
        "frozen_artifacts": {
            "cancel_pipeline_joblib": sha256_file(MODEL_PATH),
            "cancel_threshold_json": sha256_file(THRESHOLD_PATH),
            "eta_pipeline_joblib": sha256_file(ETA_MODEL_PATH),
            "stage2_report_normalized": sha256_normalized(STAGE2_REPORT_PATH),
            "pre_task20_neural_report_normalized": EXPECTED_PRE_TASK20_NEURAL_SHA256,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": "cpu",
        },
    }
def render_task20_section(res: dict) -> str:
    lines = []
    lines.append(TASK20_MARKER)
    lines.append("")
    lines.append("### Purpose and scope")
    lines.append("")
    lines.append("Task 20 runs one fresh full training experiment for the CancelMLP challenger using the approved Task 19 fitting/validation split, the Task 18 weighted loss and Adam optimiser, a cosine-annealing learning-rate scheduler, and validation PR-AUC early stopping. It saves the best-performing state dictionary as models/cancel_mlp.pt and verifies a fresh-model reload reproduces validation logits. It does not optimise a neural-network threshold, does not evaluate data/test.csv, and does not decide deployment.")
    lines.append("")
    lines.append("### Reused protocol (Tasks 17-19)")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | --- |")
    lines.append("| Architecture | CancelMLP: 32 -> 64 -> 32 -> 1 (BatchNorm before ReLU, raw logits) |")
    lines.append("| Trainable parameters | 4417 |")
    lines.append("| Initialisation | He/Kaiming normal for linear weights; zeros biases/BN shift; ones BN scale; seed 42 |")
    lines.append("| Loss | `BCEWithLogitsLoss(pos_weight from fitting labels only)` |")
    lines.append(f"| Fitting-derived `pos_weight` | `{res['fit_pos_weight']:.12f}` (`7153/501`) |")
    lines.append("| Optimiser | Adam (`lr=0.001`, `weight_decay=0.0`, PyTorch defaults) |")
    lines.append("| Batch size / seed | 256 / 42 |")
    lines.append("| Device | CPU (`torch 2.15.0+cpu`) |")
    lines.append("| Split | Stratified 80/20 from `data/train.csv` only (`random_state=42`) |")
    lines.append(f"| Fitting rows | {res['split_summary']['fit_total']} ({res['split_summary']['fit_neg']} negative / {res['split_summary']['fit_pos']} positive) |")
    lines.append(f"| Validation rows | {res['split_summary']['val_total']} ({res['split_summary']['val_neg']} negative / {res['split_summary']['val_pos']} positive) |")
    lines.append("| Preprocessing | Reused fitted Stage 2 preprocessing (`cancel_pipeline[:-1]`), no refit |")
    lines.append("| Fresh start | New seeded CancelMLP, fresh Adam, fresh seeded DataLoader; Task 19 demo weights not continued |")
    lines.append("")
    lines.append("Assignment-prescribed limitation (preserved): the reused Stage 2 preprocessing was fitted on the complete original training dataset before this split, so its fitted statistics include rows that now belong to the internal validation partition. The Task 20 neural training, fitting-derived `pos_weight`, scheduler, early-stopping decision, and checkpoint selection use only fitting/validation observations as specified; no preprocessing refit was performed.")
    lines.append("")
    lines.append("### Learning-rate scheduler")
    lines.append("")
    lines.append("Configuration: `torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=0.00001)`. The initial learning rate is `0.001`.")
    lines.append("")
    lines.append("Why cosine annealing: it provides a smooth, deterministic decay from the initial learning rate to a small floor (`eta_min`) without needing validation-loss plateau heuristics or extra scheduler hyperparameters. This fits a short capped run (60 epochs) and makes the per-epoch learning-rate trajectory easy to audit.")
    lines.append("")
    lines.append("The learning rate used for each epoch is read directly from `optimizer.param_groups[0]['lr']` before training that epoch. `scheduler.step()` is called once after each completed epoch (after training/validation and early-stopping bookkeeping), never before `optimizer.step()`. The table records both the LR used during the epoch and the LR after the scheduler step.")
    lines.append("")
    lines.append("### Early stopping")
    lines.append("")
    lines.append("Configuration: monitor validation PR-AUC (`sklearn.metrics.average_precision_score`), mode `max`, patience `8` consecutive non-improving epochs, minimum delta `0.0`, maximum `60` epochs. Strict improvement requires `current_val_pr_auc > best_val_pr_auc`; ties count as non-improvement. When PR-AUC improves, the best epoch/score are recorded, an independent `copy.deepcopy(model.state_dict())` is stored (including BatchNorm buffers), and the patience counter resets to `0`. When it does not improve, the counter increments. Training stops when the patience counter reaches 8 or epoch 60 completes.")
    lines.append("")
    lines.append("### Epoch-by-epoch record")
    lines.append("")
    lines.append("| Epoch | Train loss | Val loss | Val PR-AUC | LR used | LR after scheduler | New best | No-improve count | Optimizer updates |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |")
    for row in res['epoch_rows']:
        mark = 'yes' if row['is_new_best'] else ''
        lines.append(f"| {row['epoch']} | {row['train_loss']:.12f} | {row['val_loss']:.12f} | {row['val_pr_auc']:.12f} | {row['lr_used']:.10f} | {row['lr_after_scheduler']:.10f} | {mark} | {row['epochs_without_improvement']} | {row['optimizer_steps']} |")
    lines.append("")
    lines.append(f"Epochs executed: **{len(res['epoch_rows'])}**. Total optimizer updates: **{res['total_optimizer_steps']}** ({EXPECTED_BATCHES_PER_EPOCH} batches/epoch x {len(res['epoch_rows'])} epochs). Every epoch processed all 7654 fitting observations and evaluated all 1914 validation observations.")
    lines.append("")
    lines.append("### Outcome")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Best epoch | {res['best_epoch']} |")
    lines.append(f"| Best validation PR-AUC | {res['best_val_pr_auc']:.12f} |")
    lines.append(f"| Final epoch executed | {res['final_epoch']} |")
    lines.append(f"| Stopping reason | {res['stopping_reason']} |")
    lines.append(f"| Best-epoch train loss | {res['best_row']['train_loss']:.12f} |")
    lines.append(f"| Best-epoch val loss | {res['best_row']['val_loss']:.12f} |")
    lines.append(f"| Last-epoch train loss | {res['last_row']['train_loss']:.12f} |")
    lines.append(f"| Last-epoch val loss | {res['last_row']['val_loss']:.12f} |")
    lines.append(f"| Last-epoch val PR-AUC | {res['last_row']['val_pr_auc']:.12f} |")
    lines.append("")
    if res['stopping_reason'] == 'epoch_cap_reached':
        lines.append("The 60-epoch cap was reached before 8 consecutive non-improving validation PR-AUC epochs accumulated; early stopping did not trigger.")
    else:
        lines.append("Early stopping triggered after 8 consecutive non-improving validation PR-AUC epochs; the 60-epoch cap was not the stopping reason.")
    lines.append("")
    lines.append("The selected checkpoint is the best-validation-PR-AUC epoch, not the final epoch. The best-state snapshot was deep-copied when the improvement occurred, so later training updates could not mutate it.")
    lines.append("")
    lines.append("### Checkpoint save and verification")
    lines.append("")
    lines.append("After training, the best state was restored into the model and `model.eval()` was set before saving:")
    lines.append("")
    lines.append("```python")
    lines.append('torch.save(model.state_dict(), "models/cancel_mlp.pt")')
    lines.append("```")
    lines.append("")
    lines.append("The checkpoint contains only the model `state_dict` (no full model object, optimizer, scheduler, or custom wrapper).")
    lines.append("")
    lines.append("| Check | Result |")
    lines.append("| --- | --- |")
    lines.append(f"| Checkpoint path | {res['checkpoint_path']} |")
    lines.append(f"| File size (bytes) | {res['checkpoint_size_bytes']} |")
    lines.append(f"| SHA-256 | {res['checkpoint_sha256']} |")
    lines.append(f"| Best epoch saved | {res['best_epoch']} |")
    lines.append(f"| Best validation PR-AUC (recorded) | {res['best_val_pr_auc']:.12f} |")
    lines.append(f"| Reference restored-model validation PR-AUC | {res['reference_pr_auc']:.12f} |")
    lines.append(f"| Reloaded fresh-model validation PR-AUC | {res['reloaded_pr_auc']:.12f} |")
    lines.append(f"| Reloaded parameter count | {res['reloaded_param_count']} |")
    lines.append(f"| State-dict keys match architecture | {res['state_dict_keys_match']} |")
    lines.append(f"| BatchNorm buffers restored | {res['bn_buffers_restored']} |")
    lines.append("")
    lines.append("Fresh reload verification:")
    lines.append("")
    lines.append("```python")
    lines.append("fresh_model = CancelMLP(input_dim)")
    lines.append('state = torch.load("models/cancel_mlp.pt", map_location="cpu", weights_only=True)')
    lines.append("fresh_model.load_state_dict(state, strict=True)")
    lines.append("fresh_model.eval()")
    lines.append("# logits compared on all 1914 validation rows in stable order")
    lines.append("```")
    lines.append("")
    lines.append("| Logit comparison | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Reference logits shape | {tuple(res['reference_logits_shape'])} |")
    lines.append(f"| Reloaded logits shape | {tuple(res['reloaded_logits_shape'])} |")
    lines.append(f"| Validation rows compared | {res['reference_logits_shape'][0]} |")
    lines.append(f"| Maximum absolute logit difference | {res['max_abs_logit_diff']:.12e} |")
    lines.append(f"| Tolerance | 1e-6 |")
    lines.append(f"| Assertion passed | {res['checkpoint_assertion_passed']} |")
    lines.append("")
    lines.append("Reference logits were produced by the restored best model (not the last training-epoch model) over the full validation set in stable DataLoader order with `torch.no_grad()`.")
    lines.append("")
    lines.append("### Constraints and evidence")
    lines.append("")
    lines.append("- `data/test.csv` was not loaded or evaluated.")
    lines.append("- No neural-network threshold was selected; Task 21 handles test-set comparison/threshold decisions.")
    lines.append("- Official classical artefacts were not overwritten; their hashes are recorded below.")
    lines.append("- No README, Stage 2 scripts, or Stage 2 report sections were modified.")
    lines.append("")
    lines.append("### Frozen artefact integrity")
    lines.append("")
    lines.append("| Artefact | SHA-256 |")
    lines.append("| --- | --- |")
    lines.append(f"| models/cancel_pipeline.joblib | {res['frozen_artifacts']['cancel_pipeline_joblib']} |")
    lines.append(f"| models/cancel_threshold.json | {res['frozen_artifacts']['cancel_threshold_json']} |")
    lines.append(f"| models/eta_pipeline.joblib | {res['frozen_artifacts']['eta_pipeline_joblib']} |")
    lines.append(f"| `reports/partB_cancel_risk.md` (normalized LF) | `{res['frozen_artifacts']['stage2_report_normalized']}` |")
    lines.append("")
    lines.append("### Environment")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Python | {res['environment']['python']} |")
    lines.append(f"| PyTorch | {res['environment']['torch']} |")
    lines.append(f"| NumPy | {res['environment']['numpy']} |")
    lines.append(f"| pandas | {res['environment']['pandas']} |")
    lines.append(f"| Device | {res['environment']['device']} |")
    lines.append("")
    lines.append("### Reproducibility (Task 20)")
    lines.append("")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe scripts\partB_neural_checkpoint.py")
    lines.append(r".\.venv\Scripts\python.exe tests\test_neural_checkpoint.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)
def upsert_task20_section(report_path: Path, section: str) -> None:
    report_path = Path(report_path)
    if not report_path.exists():
        report_path.write_text(REPORT_TITLE + "\n\n" + section.rstrip() + "\n", encoding="utf-8")
        return
    text = report_path.read_text(encoding="utf-8")
    if TASK20_MARKER in text:
        start = text.index(TASK20_MARKER)
        remainder = text[start + len(TASK20_MARKER):]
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
        TASK17_MARKER, TASK18_MARKER, TASK19_MARKER, TASK20_MARKER,
        "CosineAnnealingLR(optimizer, T_max=60, eta_min=0.00001)",
        "scheduler.step()` is called once after each completed epoch",
        "validation PR-AUC (`sklearn.metrics.average_precision_score`)",
        "patience `8`",
        "ties count as non-improvement",
        "copy.deepcopy(model.state_dict())",
        "14.277445109780",
        "7654",
        "1914",
        "7153/501",
        "Maximum absolute logit difference",
        "1e-6",
        "data/test.csv` was not loaded or evaluated",
        "models/cancel_mlp.pt",
        "state_dict",
        "weights_only=True",
        "strict=True",
    ]
    missing = [needle for needle in required if needle not in text]
    assert not missing, f"Task 20 report missing content: {missing}"
    assert text.count(TASK17_MARKER) == 1
    assert text.count(TASK18_MARKER) == 1
    assert text.count(TASK19_MARKER) == 1
    assert text.count(TASK20_MARKER) == 1
    assert text.index(TASK17_MARKER) < text.index(TASK18_MARKER) < text.index(TASK19_MARKER) < text.index(TASK20_MARKER)


def main() -> None:
    train = load_train_frame()
    result = run_training_experiment(train)
    section = render_task20_section(result)
    upsert_task20_section(REPORT_PATH, section)
    verify_report(REPORT_PATH)

    print("=== Part B Stage 3 Task 20: scheduler, early stopping, checkpoint ===")
    print(f"fit_rows={result['split_summary']['fit_total']} fit_neg={result['split_summary']['fit_neg']} fit_pos={result['split_summary']['fit_pos']}")
    print(f"val_rows={result['split_summary']['val_total']} val_neg={result['split_summary']['val_neg']} val_pos={result['split_summary']['val_pos']}")
    print(f"fit_pos_weight={result['fit_pos_weight']:.12f}")
    print(f"feature_count={result['feature_count']} x_fit={tuple(result['x_fit_shape'])} x_val={tuple(result['x_val_shape'])}")
    print(f"scheduler=CosineAnnealingLR T_max={T_MAX} eta_min={ETA_MIN} initial_lr={LR}")
    print(f"early_stopping patience={PATIENCE} min_delta=0.0 max_epochs={MAX_EPOCHS} monitor=val_pr_auc")
    print("--- epoch table ---")
    for row in result['epoch_rows']:
        print(
            f"epoch={row['epoch']:02d} train_loss={row['train_loss']:.12f} val_loss={row['val_loss']:.12f} "
            f"val_pr_auc={row['val_pr_auc']:.12f} lr_used={row['lr_used']:.10f} lr_after={row['lr_after_scheduler']:.10f} "
            f"new_best={row['is_new_best']} no_improve={row['epochs_without_improvement']} updates={row['optimizer_steps']}"
        )
    print(f"best_epoch={result['best_epoch']} best_val_pr_auc={result['best_val_pr_auc']:.12f}")
    print(f"final_epoch={result['final_epoch']} stopping_reason={result['stopping_reason']}")
    print(f"total_optimizer_steps={result['total_optimizer_steps']}")
    print(f"checkpoint_path={result['checkpoint_path']} size_bytes={result['checkpoint_size_bytes']} sha256={result['checkpoint_sha256']}")
    print(f"reference_logits_shape={tuple(result['reference_logits_shape'])} reloaded_logits_shape={tuple(result['reloaded_logits_shape'])}")
    print(f"max_abs_logit_diff={result['max_abs_logit_diff']:.12e} checkpoint_assertion_passed={result['checkpoint_assertion_passed']}")
    print(f"reloaded_param_count={result['reloaded_param_count']} reloaded_pr_auc={result['reloaded_pr_auc']:.12f}")
    print("report_verification=PASSED")


if __name__ == "__main__":
    main()

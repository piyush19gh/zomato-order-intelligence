"""
Neural-network challenger for the Stage 2 cancellation-risk task.

The model consumes the fitted Stage 2 preprocessing output (a dense matrix of
``input_dim`` features) and returns raw cancellation logits. It is a separate
challenger; the official classifier remains the Stage 2 logistic regression.

Architecture (Task 17)
----------------------
``Linear(input_dim, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) ->
BatchNorm1d(32) -> ReLU -> Linear(32, 1)``

Batch normalisation precedes each ReLU, both BatchNorm layers keep trainable
affine scale/shift parameters, and the output linear layer has neither batch
normalisation nor an activation. ``forward`` returns raw logits of shape
``(batch_size, 1)``; sigmoid is intentionally omitted so training can later use
``BCEWithLogitsLoss``.

Initialisation
--------------
All three linear weight matrices use He (Kaiming) normal initialisation:
``nn.init.kaiming_normal_(weight, mode="fan_in", nonlinearity="relu")``. The
``fan_in`` mode keeps activation variance stable through ReLU layers, for which
He initialisation is the standard choice. Linear biases, BatchNorm shifts and
BatchNorm scales are set to zero/zero/one respectively.

Task 18 additions
-----------------
Reusable helpers compute the negative-to-positive class weight from supplied
fitting labels, build ``BCEWithLogitsLoss`` with that weight, and build the Adam
optimiser. They do not load data, train, step the optimiser or save weights.

Task 19 additions
-----------------
Reusable helpers create a reproducible stratified fitting/validation split,
convert transformed matrices to CPU float32 tensors/DataLoaders, run one
training epoch with the required five-step loop, and evaluate validation loss
and PR-AUC without gradient tracking. They do not perform final 60-epoch
training, early stopping, threshold optimisation, checkpoint saving or test-set
evaluation.

Task 20 additions
-----------------
Reusable helpers build the cosine-annealing scheduler, track early stopping on
validation PR-AUC, preserve an independent best-model state, and reload a saved
state dictionary into a fresh model for checkpoint verification. They do not
perform final threshold optimisation or test-set evaluation.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def compute_pos_weight(labels: np.ndarray | torch.Tensor) -> float:
    """Return negative/positive label ratio for binary positive-class weighting."""
    if isinstance(labels, torch.Tensor):
        values = labels.detach().cpu().numpy()
    elif isinstance(labels, np.ndarray):
        values = labels
    else:
        raise TypeError("labels must be a NumPy array or PyTorch tensor")

    values = np.asarray(values)
    if values.size == 0:
        raise ValueError("labels must contain at least one value")
    if not (
        np.issubdtype(values.dtype, np.number)
        or np.issubdtype(values.dtype, np.bool_)
    ):
        raise ValueError("labels must be numeric binary values (0 or 1)")
    if not np.isrealobj(values):
        raise ValueError("labels must be real binary values (0 or 1)")

    flat = values.reshape(-1)
    if not np.all((flat == 0) | (flat == 1)):
        raise ValueError("labels must be binary (only 0 and 1)")

    positives = int(np.count_nonzero(flat == 1))
    negatives = int(np.count_nonzero(flat == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("labels must contain both positive and negative classes")

    pos_weight = negatives / positives
    if not math.isfinite(pos_weight) or pos_weight <= 0:
        raise ValueError("positive-class weight must be finite and positive")
    return float(pos_weight)


def build_weighted_bce_loss(
    pos_weight: float | torch.Tensor,
    device: str | torch.device = "cpu",
    reduction: str = "mean",
) -> nn.BCEWithLogitsLoss:
    """Build BCEWithLogitsLoss with a scalar positive-class weight tensor."""
    if isinstance(pos_weight, torch.Tensor):
        if pos_weight.numel() != 1:
            raise ValueError("pos_weight tensor must contain exactly one value")
        weight_value = float(pos_weight.detach().cpu().item())
    else:
        try:
            weight_value = float(pos_weight)
        except (TypeError, ValueError) as exc:
            raise ValueError("pos_weight must be a scalar number") from exc

    if not math.isfinite(weight_value) or weight_value <= 0:
        raise ValueError("pos_weight must be finite and positive")
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError("reduction must be 'none', 'mean' or 'sum'")

    weight_tensor = torch.tensor(
        [weight_value], dtype=torch.float32, device=torch.device(device)
    )
    return nn.BCEWithLogitsLoss(
        pos_weight=weight_tensor,
        reduction=reduction,
    )


def build_adam_optimizer(
    model: nn.Module,
    lr: float = 0.001,
    weight_decay: float = 0.0,
) -> torch.optim.Adam:
    """Build Adam over the model's trainable parameters with project defaults."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not math.isfinite(float(lr)) or float(lr) <= 0:
        raise ValueError("lr must be finite and positive")
    if not math.isfinite(float(weight_decay)) or float(weight_decay) < 0:
        raise ValueError("weight_decay must be finite and non-negative")

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("model has no trainable parameters")
    return torch.optim.Adam(
        parameters,
        lr=float(lr),
        weight_decay=float(weight_decay),
    )


def get_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """Return the current learning rate from the optimizer."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer")
    if not optimizer.param_groups:
        raise ValueError("optimizer has no parameter groups")
    return float(optimizer.param_groups[0]["lr"])


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    t_max: int = 60,
    eta_min: float = 0.00001,
) -> torch.optim.lr_scheduler.CosineAnnealingLR:
    """Build the Task 20 cosine annealing learning-rate scheduler."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer")
    if int(t_max) <= 0:
        raise ValueError("t_max must be a positive integer")
    if not math.isfinite(float(eta_min)) or float(eta_min) < 0:
        raise ValueError("eta_min must be finite and non-negative")
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(t_max),
        eta_min=float(eta_min),
    )


def clone_model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Deep-copy a model state dict, including BatchNorm buffers."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    return copy.deepcopy(model.state_dict())


class EarlyStoppingPRAUC:
    """Track best validation PR-AUC and stop after patience non-improvements."""

    def __init__(self, patience: int = 8, min_delta: float = 0.0, mode: str = "max") -> None:
        if int(patience) < 0:
            raise ValueError("patience must be non-negative")
        if not math.isfinite(float(min_delta)) or float(min_delta) < 0:
            raise ValueError("min_delta must be finite and non-negative")
        if mode != "max":
            raise ValueError("mode must be 'max' for PR-AUC monitoring")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.best_state: dict[str, torch.Tensor] | None = None
        self.epochs_without_improvement = 0
        self.stopped = False
        self.stop_epoch: int | None = None

    def is_improvement(self, score: float) -> bool:
        score = float(score)
        if not math.isfinite(score):
            raise ValueError("score must be finite")
        if self.best_score is None:
            return True
        return score > (self.best_score + self.min_delta)

    def step(self, score: float, epoch: int, model: nn.Module) -> dict:
        """Update early-stopping state after an epoch's validation metric."""
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        epoch = int(epoch)
        if epoch <= 0:
            raise ValueError("epoch must be positive")
        improved = self.is_improvement(score)
        if improved:
            self.best_score = float(score)
            self.best_epoch = epoch
            self.best_state = clone_model_state(model)
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        should_stop = self.epochs_without_improvement >= self.patience and self.patience > 0
        if should_stop:
            self.stopped = True
            self.stop_epoch = epoch
        return {
            "epoch": epoch,
            "score": float(score),
            "best_score": float(self.best_score) if self.best_score is not None else None,
            "best_epoch": self.best_epoch,
            "improved": improved,
            "epochs_without_improvement": self.epochs_without_improvement,
            "patience": self.patience,
            "should_stop": should_stop,
        }


def restore_best_state(model: nn.Module, state: dict[str, torch.Tensor], strict: bool = True) -> nn.Module:
    """Restore a copied state dict into a model and return it in eval mode."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(state, dict):
        raise TypeError("state must be a state_dict dictionary")
    model.load_state_dict(state, strict=strict)
    model.eval()
    return model


def predict_logits(
    model: nn.Module,
    dataloader: DataLoader,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Collect raw logits in dataloader order without gradient tracking."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(dataloader, DataLoader):
        raise TypeError("dataloader must be a torch.utils.data.DataLoader")
    model.eval()
    device = torch.device(device)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in dataloader:
            x_batch = batch[0] if isinstance(batch, (tuple, list)) else batch
            if not isinstance(x_batch, torch.Tensor):
                raise TypeError("dataloader batch features must be a torch.Tensor")
            x_batch = x_batch.to(device=device, dtype=torch.float32)
            logits = model(x_batch)
            if logits.ndim == 1:
                logits = logits.unsqueeze(1)
            if logits.shape[1] != 1:
                raise ValueError("model must return a single logit per observation")
            chunks.append(logits.detach().cpu().numpy().astype(np.float32))
    if not chunks:
        raise ValueError("dataloader produced no batches")
    logits_all = np.concatenate(chunks, axis=0)
    if not np.isfinite(logits_all).all():
        raise ValueError("predicted logits contain NaN or infinity")
    return logits_all


def save_model_state_dict(model: nn.Module, path: str | Path) -> Path:
    """Save a model state dict only."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(path))
    return path


def load_model_state_dict(
    model: nn.Module,
    path: str | Path,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> nn.Module:
    """Load a state dict into a fresh model using safe PyTorch loading."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    state = torch.load(str(path), map_location=torch.device(device), weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("checkpoint must contain a state_dict dictionary")
    model.load_state_dict(state, strict=strict)
    model.eval()
    return model



def create_stratified_validation_split(
    frame: pd.DataFrame,
    target_column: str = "cancelled",
    order_id_column: str = "order_id",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Split original training rows into fitting/validation partitions.

    The split is stratified by ``target_column`` and preserves original row
    indices/order IDs so transformed features can be aligned back to labels.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if target_column not in frame.columns:
        raise ValueError(f"missing target column: {target_column}")
    if order_id_column not in frame.columns:
        raise ValueError(f"missing order_id column: {order_id_column}")

    labels = frame[target_column].to_numpy()
    if labels.size == 0:
        raise ValueError("frame must contain at least one row")
    unique = np.unique(labels)
    if not set(unique.tolist()).issubset({0, 1}):
        raise ValueError("target column must contain binary 0/1 labels")
    if unique.size < 2:
        raise ValueError("target column must contain both classes")

    indices = np.arange(len(frame), dtype=np.int64)
    fit_idx, val_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=labels,
        random_state=random_state,
    )
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    fit_frame = frame.iloc[fit_idx].copy()
    val_frame = frame.iloc[val_idx].copy()

    overlap = set(fit_idx.tolist()) & set(val_idx.tolist())
    fit_order_ids = fit_frame[order_id_column].astype(str).tolist()
    val_order_ids = val_frame[order_id_column].astype(str).tolist()
    order_overlap = set(fit_order_ids) & set(val_order_ids)

    result = {
        "fit_indices": fit_idx,
        "val_indices": val_idx,
        "fit_frame": fit_frame,
        "val_frame": val_frame,
        "fit_labels": fit_frame[target_column].to_numpy(dtype=np.int64),
        "val_labels": val_frame[target_column].to_numpy(dtype=np.int64),
        "fit_order_ids": fit_order_ids,
        "val_order_ids": val_order_ids,
        "overlap_count": len(overlap),
        "order_id_overlap_count": len(order_overlap),
    }
    if overlap:
        raise ValueError("fitting and validation indices overlap")
    if order_overlap:
        raise ValueError("fitting and validation order IDs overlap")
    if len(fit_idx) + len(val_idx) != len(frame):
        raise ValueError("split does not account for all rows")
    return result


def transform_split_to_tensors(
    fitted_preprocessing,
    fit_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    target_column: str = "cancelled",
) -> dict:
    """Transform fitting/validation frames with existing preprocessing into tensors."""
    if target_column not in fit_frame.columns or target_column not in val_frame.columns:
        raise ValueError(f"missing target column: {target_column}")

    fit_raw = fit_frame.drop(columns=[target_column])
    val_raw = val_frame.drop(columns=[target_column])
    fit_x = fitted_preprocessing.transform(fit_raw)
    val_x = fitted_preprocessing.transform(val_raw)
    fit_x = fit_x.toarray() if hasattr(fit_x, "toarray") else fit_x
    val_x = val_x.toarray() if hasattr(val_x, "toarray") else val_x
    fit_x = np.asarray(fit_x, dtype=np.float32)
    val_x = np.asarray(val_x, dtype=np.float32)

    fit_y = np.asarray(fit_frame[target_column].to_numpy(), dtype=np.float32).reshape(-1, 1)
    val_y = np.asarray(val_frame[target_column].to_numpy(), dtype=np.float32).reshape(-1, 1)

    if fit_x.shape[0] != fit_y.shape[0]:
        raise ValueError("fitting feature/target row count mismatch")
    if val_x.shape[0] != val_y.shape[0]:
        raise ValueError("validation feature/target row count mismatch")
    if not np.isfinite(fit_x).all() or not np.isfinite(val_x).all():
        raise ValueError("transformed features contain NaN or infinity")
    if not np.isin(fit_y, [0.0, 1.0]).all() or not np.isin(val_y, [0.0, 1.0]).all():
        raise ValueError("targets must be binary 0/1 values")

    x_fit = torch.from_numpy(fit_x)
    y_fit = torch.from_numpy(fit_y)
    x_val = torch.from_numpy(val_x)
    y_val = torch.from_numpy(val_y)
    return {
        "x_fit": x_fit,
        "y_fit": y_fit,
        "x_val": x_val,
        "y_val": y_val,
    }


def build_dataloaders(
    x_fit: torch.Tensor,
    y_fit: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    batch_size: int = 256,
    seed: int = 42,
    num_workers: int = 0,
) -> dict:
    """Build training/validation DataLoaders for Task 19."""
    for name, tensor in [("x_fit", x_fit), ("y_fit", y_fit), ("x_val", x_val), ("y_val", y_val)]:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
    if x_fit.shape[0] != y_fit.shape[0]:
        raise ValueError("fitting feature/target row count mismatch")
    if x_val.shape[0] != y_val.shape[0]:
        raise ValueError("validation feature/target row count mismatch")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    fit_dataset = TensorDataset(x_fit, y_fit)
    val_dataset = TensorDataset(x_val, y_val)
    generator = torch.Generator()
    generator.manual_seed(int(seed))

    train_loader = DataLoader(
        fit_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )
    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "fit_dataset": fit_dataset,
        "val_dataset": val_dataset,
        "generator": generator,
    }


def _batch_size_from_inputs(x_batch: torch.Tensor, y_batch: torch.Tensor) -> int:
    if not isinstance(x_batch, torch.Tensor) or not isinstance(y_batch, torch.Tensor):
        raise TypeError("batch inputs must be torch tensors")
    if x_batch.shape[0] != y_batch.shape[0]:
        raise ValueError("batch feature/target row count mismatch")
    return int(x_batch.shape[0])


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str | torch.device = "cpu",
) -> dict:
    """Run one training epoch using the required five-step batch loop."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(dataloader, DataLoader):
        raise TypeError("dataloader must be a torch.utils.data.DataLoader")
    if not isinstance(criterion, nn.Module):
        raise TypeError("criterion must be a torch.nn.Module")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer")

    model.train()
    total_loss = 0.0
    total_examples = 0
    batch_count = 0
    optimizer_steps = 0
    device = torch.device(device)

    for x_batch, y_batch in dataloader:
        batch_size = _batch_size_from_inputs(x_batch, y_batch)
        x_batch = x_batch.to(device=device, dtype=torch.float32)
        y_batch = y_batch.to(device=device, dtype=torch.float32)
        if y_batch.ndim == 1:
            y_batch = y_batch.unsqueeze(1)
        if x_batch.shape[0] != y_batch.shape[0]:
            raise ValueError("batch feature/target row count mismatch")

        optimizer.zero_grad()
        logits = model(x_batch)
        if logits.shape != y_batch.shape:
            raise ValueError(
                f"logit/target shape mismatch: {tuple(logits.shape)} vs {tuple(y_batch.shape)}"
            )
        loss = criterion(logits, y_batch)
        if not torch.isfinite(loss):
            raise ValueError("training loss is not finite")
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size
        batch_count += 1
        optimizer_steps += 1

    if total_examples == 0:
        raise ValueError("dataloader produced no batches")
    mean_loss = total_loss / total_examples
    if not math.isfinite(mean_loss):
        raise ValueError("epoch loss is not finite")
    return {
        "loss": float(mean_loss),
        "examples": total_examples,
        "batch_count": batch_count,
        "optimizer_steps": optimizer_steps,
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
    }


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str | torch.device = "cpu",
) -> dict:
    """Evaluate weighted loss and PR-AUC without gradient tracking."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(dataloader, DataLoader):
        raise TypeError("dataloader must be a torch.utils.data.DataLoader")
    if not isinstance(criterion, nn.Module):
        raise TypeError("criterion must be a torch.nn.Module")

    model.eval()
    total_loss = 0.0
    total_examples = 0
    batch_count = 0
    probs_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    logits_all: list[np.ndarray] = []
    device = torch.device(device)

    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            batch_size = _batch_size_from_inputs(x_batch, y_batch)
            x_batch = x_batch.to(device=device, dtype=torch.float32)
            y_batch = y_batch.to(device=device, dtype=torch.float32)
            if y_batch.ndim == 1:
                y_batch = y_batch.unsqueeze(1)
            logits = model(x_batch)
            if logits.shape != y_batch.shape:
                raise ValueError(
                    f"logit/target shape mismatch: {tuple(logits.shape)} vs {tuple(y_batch.shape)}"
                )
            loss = criterion(logits, y_batch)
            if not torch.isfinite(loss):
                raise ValueError("validation loss is not finite")

            probs = torch.sigmoid(logits)
            if not torch.isfinite(probs).all():
                raise ValueError("validation probabilities are not finite")
            logits_np = logits.detach().cpu().numpy().reshape(-1, 1).astype(np.float32)
            probs_np = probs.detach().cpu().numpy().reshape(-1)
            targets_np = y_batch.detach().cpu().numpy().reshape(-1)
            if np.any((probs_np < 0.0) | (probs_np > 1.0)):
                raise ValueError("validation probabilities must be in [0, 1]")
            logits_all.append(logits_np)
            probs_all.append(probs_np)
            targets_all.append(targets_np)

            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size
            batch_count += 1

    if total_examples == 0:
        raise ValueError("dataloader produced no batches")

    logits_flat = np.concatenate(logits_all, axis=0)
    probs_flat = np.concatenate(probs_all)
    targets_flat = np.concatenate(targets_all)
    if probs_flat.shape[0] != targets_flat.shape[0] or logits_flat.shape[0] != targets_flat.shape[0]:
        raise ValueError("probability/target alignment mismatch")
    if not np.isin(targets_flat, [0.0, 1.0]).all():
        raise ValueError("validation targets must be binary")
    pr_auc = float(average_precision_score(targets_flat, probs_flat))
    mean_loss = total_loss / total_examples
    if not math.isfinite(mean_loss) or not math.isfinite(pr_auc):
        raise ValueError("validation metrics are not finite")
    return {
        "loss": float(mean_loss),
        "pr_auc": pr_auc,
        "examples": total_examples,
        "batch_count": batch_count,
        "logits": logits_flat,
        "probabilities": probs_flat,
        "targets": targets_flat,
    }


class CancelMLP(nn.Module):
    """Two-hidden-layer multi-layer perceptron returning raw cancellation logits."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        if int(input_dim) <= 0:
            raise ValueError("input_dim must be a positive integer")

        self.input_dim = int(input_dim)

        self.fc1 = nn.Linear(self.input_dim, 64, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()

        self.fc2 = nn.Linear(64, 32, bias=True)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()

        self.out = nn.Linear(32, 1, bias=True)

        self._initialise_parameters()

    def _initialise_parameters(self) -> None:
        """Apply He normal initialisation to weights; zero biases and BN shift."""
        for linear in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(
                linear.weight, mode="fan_in", nonlinearity="relu"
            )
            nn.init.zeros_(linear.bias)
        for batch_norm in (self.bn1, self.bn2):
            nn.init.ones_(batch_norm.weight)
            nn.init.zeros_(batch_norm.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.bn1(self.fc1(x)))
        x = self.relu2(self.bn2(self.fc2(x)))
        return self.out(x)

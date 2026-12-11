"""
Part B Stage 3 - Task 18: weighted binary cross-entropy and Adam.

The script verifies the full-training positive-class weight, checks the weighted
loss numerically against a manual stable formula, builds Adam over the existing
``CancelMLP`` parameters, and runs a gradient-only smoke check on a small real
transformed training batch. It never calls ``optimizer.step()``, never trains,
never saves weights and never loads the test set.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from neural_challenger import (  # noqa: E402
    CancelMLP,
    build_adam_optimizer,
    build_weighted_bce_loss,
    compute_pos_weight,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
ETA_MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
STAGE2_REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"
REPORT_PATH = REPO_ROOT / "reports" / "partB_neural_challenger.md"

TARGET = "cancelled"
SEED = 42
EXPECTED_TRAIN_ROWS = 9568
EXPECTED_NEGATIVES = 8942
EXPECTED_POSITIVES = 626
EXPECTED_WEIGHT = 14.284345047923
EXPECTED_FEATURE_COUNT = 32
EXPECTED_PARAMETER_COUNT = 4417
EXPECTED_STAGE2_REPORT_SHA256 = "3bf40c3581c201057b5f5499e20ba930eda271cddb53dd8ab0b60e46f57a7386"
NUMERIC_LOGITS = [[-2.0], [-0.5], [0.25], [1.5]]
NUMERIC_TARGETS = [[0.0], [0.0], [1.0], [1.0]]
NUMERIC_POS_WEIGHT = 3.0
LOSS_TOLERANCE = 1e-6

TASK17_MARKER = "## Task 17 - Neural-network architecture"
TASK18_MARKER = "## Task 18 - Weighted binary cross-entropy and Adam optimiser"
REPORT_TITLE = "# Part B Stage 3 - Neural-network challenger"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_normalized(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_training_data() -> tuple[pd.DataFrame, np.ndarray]:
    train = pd.read_csv(TRAIN_PATH)
    assert len(train) == EXPECTED_TRAIN_ROWS, len(train)
    assert TARGET in train.columns
    labels = train[TARGET].to_numpy()
    return train, labels


def class_distribution(labels: np.ndarray) -> dict:
    total = int(labels.size)
    positives = int(np.count_nonzero(labels == 1))
    negatives = int(np.count_nonzero(labels == 0))
    return {
        "total": total,
        "negatives": negatives,
        "positives": positives,
        "positive_rate": positives / total,
    }


def select_smoke_indices(labels: np.ndarray) -> list[int]:
    negative_indices = np.flatnonzero(labels == 0)[:4].tolist()
    positive_indices = np.flatnonzero(labels == 1)[:4].tolist()
    indices = negative_indices + positive_indices
    assert len(indices) == 8
    assert len(set(indices)) == 8
    assert set(labels[indices].tolist()) == {0, 1}
    return indices


def manual_weighted_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float,
    reduction: str = "mean",
) -> torch.Tensor:
    logits = torch.as_tensor(logits, dtype=torch.float32)
    targets = torch.as_tensor(targets, dtype=torch.float32)
    weight = torch.as_tensor(pos_weight, dtype=torch.float32)
    losses = -(
        weight * targets * F.logsigmoid(logits)
        + (1.0 - targets) * F.logsigmoid(-logits)
    )
    if reduction == "none":
        return losses
    if reduction == "mean":
        return losses.mean()
    if reduction == "sum":
        return losses.sum()
    raise ValueError("reduction must be 'none', 'mean' or 'sum'")


def run_numerical_loss_verification() -> dict:
    logits = torch.tensor(NUMERIC_LOGITS, dtype=torch.float32)
    targets = torch.tensor(NUMERIC_TARGETS, dtype=torch.float32)
    assert logits.shape == targets.shape == (4, 1)
    assert set(targets.flatten().tolist()) == {0.0, 1.0}

    unweighted = nn.BCEWithLogitsLoss(reduction="mean")(logits, targets)
    weighted = build_weighted_bce_loss(NUMERIC_POS_WEIGHT)(logits, targets)
    manual_unweighted = manual_weighted_bce(logits, targets, 1.0, "mean")
    manual_weighted = manual_weighted_bce(
        logits, targets, NUMERIC_POS_WEIGHT, "mean"
    )

    unweighted_none = nn.BCEWithLogitsLoss(reduction="none")(logits, targets)
    weighted_none = build_weighted_bce_loss(
        NUMERIC_POS_WEIGHT, reduction="none"
    )(logits, targets)
    manual_none = manual_weighted_bce(
        logits, targets, NUMERIC_POS_WEIGHT, "none"
    )

    negative_mask = targets == 0
    positive_mask = targets == 1
    negative_max_abs_diff = float(
        (weighted_none[negative_mask] - unweighted_none[negative_mask])
        .abs()
        .max()
        .item()
    )
    positive_max_abs_diff = float(
        (
            weighted_none[positive_mask]
            - unweighted_none[positive_mask] * NUMERIC_POS_WEIGHT
        )
        .abs()
        .max()
        .item()
    )
    manual_none_max_abs_diff = float(
        (weighted_none - manual_none).abs().max().item()
    )

    unweighted_abs_diff = float((unweighted - manual_unweighted).abs().item())
    weighted_abs_diff = float((weighted - manual_weighted).abs().item())

    assert unweighted_abs_diff <= LOSS_TOLERANCE, unweighted_abs_diff
    assert weighted_abs_diff <= LOSS_TOLERANCE, weighted_abs_diff
    assert manual_none_max_abs_diff <= LOSS_TOLERANCE, manual_none_max_abs_diff
    assert negative_max_abs_diff <= LOSS_TOLERANCE, negative_max_abs_diff
    assert positive_max_abs_diff <= LOSS_TOLERANCE, positive_max_abs_diff
    assert torch.allclose(
        weighted_none[negative_mask],
        unweighted_none[negative_mask],
        rtol=0.0,
        atol=LOSS_TOLERANCE,
    )
    assert torch.allclose(
        weighted_none[positive_mask],
        unweighted_none[positive_mask] * NUMERIC_POS_WEIGHT,
        rtol=0.0,
        atol=LOSS_TOLERANCE,
    )

    return {
        "logits": [float(value) for value in logits.flatten()],
        "targets": [float(value) for value in targets.flatten()],
        "pos_weight": NUMERIC_POS_WEIGHT,
        "unweighted": float(unweighted.item()),
        "manual_unweighted": float(manual_unweighted.item()),
        "weighted": float(weighted.item()),
        "manual_weighted": float(manual_weighted.item()),
        "unweighted_abs_diff": unweighted_abs_diff,
        "weighted_abs_diff": weighted_abs_diff,
        "manual_none_max_abs_diff": manual_none_max_abs_diff,
        "unweighted_example_losses": [
            float(value) for value in unweighted_none.flatten()
        ],
        "weighted_example_losses": [
            float(value) for value in weighted_none.flatten()
        ],
        "negative_losses": [
            float(value) for value in unweighted_none[negative_mask].flatten()
        ],
        "weighted_negative_losses": [
            float(value) for value in weighted_none[negative_mask].flatten()
        ],
        "positive_losses": [
            float(value) for value in unweighted_none[positive_mask].flatten()
        ],
        "weighted_positive_losses": [
            float(value) for value in weighted_none[positive_mask].flatten()
        ],
        "negative_max_abs_diff": negative_max_abs_diff,
        "positive_max_abs_diff": positive_max_abs_diff,
        "negative_unchanged": True,
        "positive_scaled": True,
        "tolerance": LOSS_TOLERANCE,
    }


def run_integration_smoke_check(
    train: pd.DataFrame, labels: np.ndarray, pos_weight: float
) -> dict:
    cancel_pipeline = joblib.load(MODEL_PATH)
    assert [name for name, _ in cancel_pipeline.steps] == [
        "features",
        "preprocess",
        "model",
    ]
    fitted_preprocessing = cancel_pipeline[:-1]
    assert [name for name, _ in fitted_preprocessing.steps] == [
        "features",
        "preprocess",
    ]

    indices = select_smoke_indices(labels)
    sample_frame = train.iloc[indices]
    raw_features = sample_frame.drop(columns=[TARGET])
    transformed = fitted_preprocessing.transform(raw_features)
    transformed = (
        transformed.toarray() if hasattr(transformed, "toarray") else transformed
    )
    matrix = np.asarray(transformed, dtype=np.float32)
    target_values = np.asarray(
        sample_frame[TARGET].to_numpy(dtype=np.float32).reshape(-1, 1),
        dtype=np.float32,
    )
    feature_names = cancel_pipeline.named_steps[
        "preprocess"
    ].get_feature_names_out().tolist()

    assert matrix.shape == (8, EXPECTED_FEATURE_COUNT)
    assert target_values.shape == (8, 1)
    assert np.isfinite(matrix).all()
    assert set(target_values.flatten().tolist()) == {0.0, 1.0}
    assert len(feature_names) == EXPECTED_FEATURE_COUNT

    input_tensor = torch.from_numpy(matrix)
    target_tensor = torch.from_numpy(target_values)
    assert input_tensor.shape == (8, EXPECTED_FEATURE_COUNT)
    assert input_tensor.dtype == torch.float32
    assert target_tensor.shape == (8, 1)
    assert target_tensor.dtype == torch.float32

    torch.manual_seed(SEED)
    model = CancelMLP(input_tensor.shape[1])
    model_parameter_count = int(
        sum(parameter.numel() for parameter in model.parameters())
    )
    assert model_parameter_count == EXPECTED_PARAMETER_COUNT

    optimizer = build_adam_optimizer(model)
    model_parameters = list(model.parameters())
    optimizer_parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]
    model_parameter_ids = [id(parameter) for parameter in model_parameters]
    optimizer_parameter_ids = [id(parameter) for parameter in optimizer_parameters]
    parameter_coverage = (
        len(optimizer_parameter_ids) == len(set(optimizer_parameter_ids))
        and set(optimizer_parameter_ids) == set(model_parameter_ids)
    )
    assert parameter_coverage
    optimizer_element_count = int(
        sum(parameter.numel() for parameter in optimizer_parameters)
    )
    assert optimizer_element_count == EXPECTED_PARAMETER_COUNT

    loss_fn = build_weighted_bce_loss(pos_weight)
    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    model.train()
    logits = model(input_tensor)
    loss = loss_fn(logits, target_tensor)
    assert logits.shape == (8, 1)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss).all()

    loss.backward()
    gradients = {
        name: parameter.grad
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    assert len(gradients) == len(model_parameters)
    assert all(gradient is not None for gradient in gradients.values())
    assert all(torch.isfinite(gradient).all() for gradient in gradients.values())
    gradient_norm = float(
        torch.sqrt(
            sum(
                (gradient.detach() ** 2).sum()
                for gradient in gradients.values()
                if gradient is not None
            )
        ).item()
    )

    parameters_unchanged = all(
        torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )
    optimizer_state_empty = len(optimizer.state) == 0
    assert parameters_unchanged
    assert optimizer_state_empty

    group = optimizer.param_groups[0]
    return {
        "sample_indices": indices,
        "sample_labels": [int(value) for value in target_values.flatten()],
        "feature_count": len(feature_names),
        "input_shape": list(input_tensor.shape),
        "input_dtype": str(input_tensor.dtype),
        "target_shape": list(target_tensor.shape),
        "target_dtype": str(target_tensor.dtype),
        "logits_shape": list(logits.shape),
        "logits_dtype": str(logits.dtype),
        "loss": float(loss.item()),
        "gradient_count": len(gradients),
        "gradients_finite": True,
        "gradient_norm": gradient_norm,
        "parameters_unchanged": parameters_unchanged,
        "optimizer_state_empty": optimizer_state_empty,
        "model_parameter_count": model_parameter_count,
        "optimizer_parameter_tensor_count": len(optimizer_parameters),
        "optimizer_element_count": optimizer_element_count,
        "parameter_coverage": parameter_coverage,
        "optimizer_type": type(optimizer).__name__,
        "learning_rate": float(group["lr"]),
        "betas": [float(value) for value in group["betas"]],
        "eps": float(group["eps"]),
        "weight_decay": float(group["weight_decay"]),
        "amsgrad": bool(group["amsgrad"]),
        "optimizer_step_called": False,
    }


def render_task18_section(res: dict) -> str:
    lines: list[str] = []
    lines.append(TASK18_MARKER)
    lines.append("")
    lines.append("### Purpose and scope")
    lines.append("")
    lines.append("Task 18 configures the imbalance-aware loss and Adam optimiser for the Task 17 `CancelMLP`. It performs numerical loss verification and a gradient-only integration smoke check. It does not implement the Task 19 training loop, does not call `optimizer.step()`, does not train or save weights, and does not load or evaluate `data/test.csv`.")
    lines.append("")
    lines.append("### Training class distribution")
    lines.append("")
    lines.append("The distribution below was calculated from `data/train.csv` only:")
    lines.append("")
    lines.append("| Partition | Rows | Negative (0) | Positive (1) | Positive rate |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    lines.append(f"| Full training data | {res['distribution']['total']} | {res['distribution']['negatives']} | {res['distribution']['positives']} | {res['distribution']['positive_rate']:.12f} |")
    lines.append("")
    lines.append("### Positive-class weighting")
    lines.append("")
    lines.append("The reusable helper computes the weight from supplied fitting labels only:")
    lines.append("")
    lines.append("```text")
    lines.append("pos_weight = number_of_negative_labels / number_of_positive_labels")
    lines.append(f"pos_weight = {res['distribution']['negatives']} / {res['distribution']['positives']} = {res['pos_weight']:.12f}")
    lines.append("```")
    lines.append("")
    lines.append(f"The independent ratio calculation gives `{res['independent_pos_weight']:.12f}` and matches the helper. The full-training weight **{res['pos_weight']:.12f}** is used only for Task 18 verification.")
    lines.append("")
    lines.append("Task 19 must calculate the operational weight from its actual fitting partition, excluding validation labels. That future fitting partition weight may differ slightly from this full-training verification value; it must not be hardcoded, and the helper does not load any dataset internally.")
    lines.append("")
    lines.append("### Weighted BCE loss configuration")
    lines.append("")
    lines.append("| Item | Configuration |")
    lines.append("| --- | --- |")
    lines.append("| Loss | `nn.BCEWithLogitsLoss` |")
    lines.append(f"| `pos_weight` | `torch.tensor([{res['pos_weight']:.12f}], dtype=torch.float32, device=cpu)` |")
    lines.append(f"| `pos_weight` shape | `{tuple(res['loss']['pos_weight_shape'])}` |")
    lines.append(f"| `pos_weight` dtype | `{res['loss']['pos_weight_dtype']}` |")
    lines.append(f"| `pos_weight` device | `{res['loss']['pos_weight_device']}` |")
    lines.append(f"| Reduction | `{res['loss']['reduction']}` |")
    lines.append("| Model output | Raw logits of shape `(batch_size, 1)` |")
    lines.append("| Target | Binary `float32` values of shape `(batch_size, 1)` |")
    lines.append("")
    lines.append("Sigmoid is deliberately **not** applied before the loss. `BCEWithLogitsLoss` fuses sigmoid and binary cross-entropy into a numerically stable log-sum-exp calculation, avoiding a separate `log(sigmoid(z))` that can underflow or produce infinities. The model therefore keeps its Task 17 raw-logit output; sigmoid is used only when probabilities are needed for evaluation.")
    lines.append("")
    lines.append("### Manual and PyTorch loss agreement")
    lines.append("")
    lines.append("A deterministic synthetic example with both classes was used. The manual calculation implements the stable equivalent of:")
    lines.append("")
    lines.append("```text")
    lines.append("loss_i = -[w*y*log(sigmoid(z)) + (1-y)*log(1-sigmoid(z))]")
    lines.append("```")
    lines.append("")
    lines.append("| # | Raw logit z | Target y |")
    lines.append("| ---: | ---: | ---: |")
    for index, (logit, target) in enumerate(
        zip(res["numeric"]["logits"], res["numeric"]["targets"]), start=1
    ):
        lines.append(f"| {index} | {logit:.6f} | {target:.1f} |")
    lines.append("")
    lines.append("| Quantity | Value |")
    lines.append("| --- | ---: |")
    lines.append(f"| Unweighted BCE (PyTorch mean) | {res['numeric']['unweighted']:.12f} |")
    lines.append(f"| Unweighted BCE (manual mean) | {res['numeric']['manual_unweighted']:.12f} |")
    lines.append(f"| Weighted BCE (PyTorch mean) | {res['numeric']['weighted']:.12f} |")
    lines.append(f"| Weighted BCE (manual mean) | {res['numeric']['manual_weighted']:.12f} |")
    lines.append(f"| Unweighted absolute difference | {res['numeric']['unweighted_abs_diff']:.3e} |")
    lines.append(f"| Weighted absolute difference | {res['numeric']['weighted_abs_diff']:.3e} |")
    lines.append("")
    lines.append(f"Numerical equality assertion: **PASSED** with `atol={res['numeric']['tolerance']:.0e}`. The manual weighted mean and `BCEWithLogitsLoss` agree, and `reduction='none'` agrees with the manual per-example losses to `{res['numeric']['manual_none_max_abs_diff']:.3e}`.")
    lines.append("")
    lines.append("### Positive/negative example weighting verification")
    lines.append("")
    lines.append("| Example | Target | Unweighted loss | Weighted loss | Check |")
    lines.append("| ---: | ---: | ---: | ---: | --- |")
    for index, (target, base, weighted) in enumerate(
        zip(
            res["numeric"]["targets"],
            res["numeric"]["unweighted_example_losses"],
            res["numeric"]["weighted_example_losses"],
        ),
        start=1,
    ):
        check = "unchanged" if target == 0 else f"x{res['numeric']['pos_weight']:.1f}"
        lines.append(f"| {index} | {target:.1f} | {base:.12f} | {weighted:.12f} | {check} |")
    lines.append("")
    lines.append(f"- Negative-example losses unchanged: **{res['numeric']['negative_unchanged']}** (maximum absolute difference `{res['numeric']['negative_max_abs_diff']:.3e}`).")
    lines.append(f"- Positive-example losses multiplied by `pos_weight`: **{res['numeric']['positive_scaled']}** (maximum absolute difference `{res['numeric']['positive_max_abs_diff']:.3e}`).")
    lines.append("")
    lines.append("### Adam optimiser")
    lines.append("")
    lines.append("The reusable Adam builder passes `model.parameters()` trainable tensors to `torch.optim.Adam` with the requested learning rate and weight decay, leaving all other Adam settings at installed PyTorch defaults:")
    lines.append("")
    lines.append("| Setting | Actual value |")
    lines.append("| --- | --- |")
    lines.append(f"| Optimiser | `torch.optim.{res['smoke']['optimizer_type']}` |")
    lines.append(f"| Initial learning rate | `{res['smoke']['learning_rate']}` |")
    lines.append(f"| Betas | `{tuple(res['smoke']['betas'])}` |")
    lines.append(f"| Epsilon | `{res['smoke']['eps']}` |")
    lines.append(f"| Weight decay | `{res['smoke']['weight_decay']}` |")
    lines.append(f"| AMSGrad | `{res['smoke']['amsgrad']}` |")
    lines.append(f"| Trainable parameter tensors | `{res['smoke']['optimizer_parameter_tensor_count']}` |")
    lines.append(f"| Trainable parameter elements | `{res['smoke']['optimizer_element_count']}` |")
    lines.append(f"| Every trainable parameter exactly once | **{res['smoke']['parameter_coverage']}** |")
    lines.append("")
    lines.append("Adam is used because it maintains per-parameter first- and second-moment estimates, which gives stable adaptive steps for this small MLP without manual learning-rate tuning. `lr=0.001` is the standard conservative starting rate, and `weight_decay=0.0` keeps the baseline focused on the weighted loss rather than adding regularisation. No scheduler is introduced in Task 18.")
    lines.append("")
    lines.append("### Integration smoke check")
    lines.append("")
    lines.append("The fitted Stage 2 preprocessing was loaded from `models/cancel_pipeline.joblib` and reused without refitting. Only a small deterministic set of real training rows was transformed; the test set was not loaded.")
    lines.append("")
    lines.append("| Check | Result |")
    lines.append("| --- | --- |")
    lines.append(f"| Training row indices | `{res['smoke']['sample_indices']}` |")
    lines.append(f"| Training labels | `{res['smoke']['sample_labels']}` |")
    lines.append(f"| Input feature count | `{res['smoke']['feature_count']}` |")
    lines.append(f"| Input shape | `{tuple(res['smoke']['input_shape'])}` |")
    lines.append(f"| Input dtype | `{res['smoke']['input_dtype']}` |")
    lines.append(f"| Target shape | `{tuple(res['smoke']['target_shape'])}` |")
    lines.append(f"| Target dtype | `{res['smoke']['target_dtype']}` |")
    lines.append(f"| Logits shape | `{tuple(res['smoke']['logits_shape'])}` |")
    lines.append(f"| Logits dtype | `{res['smoke']['logits_dtype']}` |")
    lines.append(f"| Weighted loss | `{res['smoke']['loss']:.12f}` |")
    lines.append(f"| Finite gradients | `{res['smoke']['gradients_finite']}` ({res['smoke']['gradient_count']}/{res['smoke']['gradient_count']} parameter tensors) |")
    lines.append(f"| Gradient L2 norm | `{res['smoke']['gradient_norm']:.12f}` |")
    lines.append(f"| Trainable parameters unchanged | `{res['smoke']['parameters_unchanged']}` |")
    lines.append(f"| Optimiser state entries after backward | `0` (no `optimizer.step()`) |")
    lines.append(f"| Fresh disposable `CancelMLP` parameters | `{res['smoke']['model_parameter_count']}` |")
    lines.append("")
    lines.append("The batch contains both negative and positive labels. Backward propagation produced finite gradients for all ten trainable parameter tensors (4,417 elements), and every trainable parameter value remained unchanged because no optimiser step was taken.")
    lines.append("")
    lines.append("### No training or test-set evaluation")
    lines.append("")
    lines.append("No optimiser update, model training, DataLoader, validation split, scheduler, early stopping, checkpoint or weight save occurred in Task 18. `optimizer.step()` was not called, `models/cancel_mlp.pt` was not created, and `data/test.csv` was not loaded or evaluated.")
    lines.append("")
    lines.append("### Frozen artefacts")
    lines.append("")
    lines.append("Previously completed artefacts were read-only and remain unchanged:")
    lines.append("")
    lines.append("| Artefact | SHA-256 |")
    lines.append("| --- | --- |")
    for row in res["artifacts"]:
        lines.append(f"| `{row['path']}` | `{row['sha256']}` |")
    lines.append(f"| `reports/partB_cancel_risk.md` (normalized LF) | `{res['stage2_report_sha256']}` |")
    lines.append("")
    lines.append(f"The frozen Stage 2 threshold remains `{res['threshold']:.2f}`. Task 17's architecture and 4,417-parameter count are preserved.")
    lines.append("")
    lines.append("### Environment")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Python | `{res['environment']['python']}` |")
    lines.append(f"| PyTorch | `{res['environment']['torch']}` |")
    lines.append(f"| Device | `{res['environment']['device']}` |")
    lines.append("")
    lines.append("### Reproducibility (Task 18)")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_neural_loss_optimizer.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_neural_loss_optimizer.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def upsert_task18_section(report_path: Path, section: str) -> None:
    """Insert or replace only the Task 18 level-two section, preserving others."""
    report_path = Path(report_path)
    if not report_path.exists():
        report_path.write_text(
            REPORT_TITLE + "\n\n" + section.rstrip() + "\n",
            encoding="utf-8",
        )
        return

    text = report_path.read_text(encoding="utf-8")
    if TASK18_MARKER in text:
        start = text.index(TASK18_MARKER)
        remainder = text[start + len(TASK18_MARKER):]
        next_section = remainder.find("\n## ")
        if next_section == -1:
            new_text = text[:start].rstrip() + "\n\n" + section.rstrip()
        else:
            tail = remainder[next_section:].lstrip("\n")
            new_text = (
                text[:start].rstrip()
                + "\n\n"
                + section.rstrip()
                + "\n\n"
                + tail
            )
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
        "Training class distribution",
        "8942",
        "626",
        "14.284345047923",
        "future fitting partition",
        "BCEWithLogitsLoss",
        "pos_weight",
        "Sigmoid is deliberately **not** applied",
        "Manual and PyTorch loss agreement",
        "Numerical equality assertion: **PASSED**",
        "Negative-example losses unchanged: **True**",
        "Positive-example losses multiplied by `pos_weight`: **True**",
        "torch.optim.Adam",
        "0.001",
        "(0.9, 0.999)",
        "1e-08",
        "Integration smoke check",
        "Finite gradients",
        "Trainable parameters unchanged",
        "No training or test-set evaluation",
        "data/test.csv",
        "4417",
    ]
    missing = [needle for needle in required if needle not in text]
    assert not missing, f"Task 18 report missing content: {missing}"
    assert text.count(TASK17_MARKER) == 1
    assert text.count(TASK18_MARKER) == 1
    assert text.index(TASK17_MARKER) < text.index(TASK18_MARKER)


def main() -> None:
    train, labels = load_training_data()
    distribution = class_distribution(labels)
    assert distribution["total"] == EXPECTED_TRAIN_ROWS
    assert distribution["negatives"] == EXPECTED_NEGATIVES
    assert distribution["positives"] == EXPECTED_POSITIVES

    pos_weight = compute_pos_weight(labels)
    independent_pos_weight = (
        distribution["negatives"] / distribution["positives"]
    )
    assert math.isclose(
        pos_weight,
        independent_pos_weight,
        rel_tol=0.0,
        abs_tol=1e-15,
    )
    assert abs(pos_weight - EXPECTED_WEIGHT) <= 1e-12

    numeric = run_numerical_loss_verification()
    loss_fn = build_weighted_bce_loss(pos_weight)
    loss_info = {
        "pos_weight_shape": list(loss_fn.pos_weight.shape),
        "pos_weight_dtype": str(loss_fn.pos_weight.dtype),
        "pos_weight_device": str(loss_fn.pos_weight.device),
        "reduction": loss_fn.reduction,
    }

    smoke = run_integration_smoke_check(train, labels, pos_weight)
    assert smoke["learning_rate"] == 0.001
    assert smoke["weight_decay"] == 0.0
    assert smoke["betas"] == [0.9, 0.999]
    assert smoke["eps"] == 1e-8

    threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    assert abs(float(threshold["threshold"]) - 0.09) < 1e-12
    artifacts = [
        {"path": "models/cancel_pipeline.joblib", "sha256": sha256_file(MODEL_PATH)},
        {"path": "models/cancel_threshold.json", "sha256": sha256_file(THRESHOLD_PATH)},
        {"path": "models/eta_pipeline.joblib", "sha256": sha256_file(ETA_MODEL_PATH)},
    ]
    expected_hashes = {
        "models/cancel_pipeline.joblib": "ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab",
        "models/cancel_threshold.json": "76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27",
        "models/eta_pipeline.joblib": "cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0",
    }
    for row in artifacts:
        assert row["sha256"] == expected_hashes[row["path"]]

    stage2_report_sha256 = sha256_normalized(STAGE2_REPORT_PATH)
    assert stage2_report_sha256 == EXPECTED_STAGE2_REPORT_SHA256

    result = {
        "distribution": distribution,
        "pos_weight": pos_weight,
        "independent_pos_weight": independent_pos_weight,
        "numeric": numeric,
        "loss": loss_info,
        "smoke": smoke,
        "artifacts": artifacts,
        "stage2_report_sha256": stage2_report_sha256,
        "threshold": float(threshold["threshold"]),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
        },
    }

    section = render_task18_section(result)
    upsert_task18_section(REPORT_PATH, section)
    verify_report(REPORT_PATH)

    print("=== Part B Stage 3 Task 18: weighted BCE and Adam ===")
    print(f"train_rows={distribution['total']}")
    print(f"negatives={distribution['negatives']} positives={distribution['positives']}")
    print(f"positive_rate={distribution['positive_rate']:.12f}")
    print(f"pos_weight={pos_weight:.12f}")
    print(f"independent_pos_weight={independent_pos_weight:.12f}")
    print(f"pos_weight_match={math.isclose(pos_weight, independent_pos_weight, rel_tol=0.0, abs_tol=1e-15)}")
    print("--- numerical loss verification ---")
    print(f"synthetic_logits={numeric['logits']}")
    print(f"synthetic_targets={numeric['targets']}")
    print(f"synthetic_pos_weight={numeric['pos_weight']}")
    print(f"unweighted_bce={numeric['unweighted']:.12f}")
    print(f"manual_unweighted_bce={numeric['manual_unweighted']:.12f}")
    print(f"weighted_bce={numeric['weighted']:.12f}")
    print(f"manual_weighted_bce={numeric['manual_weighted']:.12f}")
    print(f"unweighted_abs_diff={numeric['unweighted_abs_diff']:.3e}")
    print(f"weighted_abs_diff={numeric['weighted_abs_diff']:.3e}")
    print(f"negative_unchanged={numeric['negative_unchanged']} max_abs_diff={numeric['negative_max_abs_diff']:.3e}")
    print(f"positive_scaled={numeric['positive_scaled']} max_abs_diff={numeric['positive_max_abs_diff']:.3e}")
    print("--- integration smoke check ---")
    print(f"sample_indices={smoke['sample_indices']}")
    print(f"sample_labels={smoke['sample_labels']}")
    print(f"input_shape={tuple(smoke['input_shape'])} dtype={smoke['input_dtype']}")
    print(f"target_shape={tuple(smoke['target_shape'])} dtype={smoke['target_dtype']}")
    print(f"logits_shape={tuple(smoke['logits_shape'])} dtype={smoke['logits_dtype']}")
    print(f"weighted_loss={smoke['loss']:.12f}")
    print(f"gradients_finite={smoke['gradients_finite']} grad_tensors={smoke['gradient_count']} grad_norm={smoke['gradient_norm']:.12f}")
    print(f"parameters_unchanged={smoke['parameters_unchanged']}")
    print(f"optimizer={smoke['optimizer_type']} lr={smoke['learning_rate']} betas={tuple(smoke['betas'])} eps={smoke['eps']} weight_decay={smoke['weight_decay']} amsgrad={smoke['amsgrad']}")
    print(f"optimizer_parameter_tensors={smoke['optimizer_parameter_tensor_count']} elements={smoke['optimizer_element_count']} coverage={smoke['parameter_coverage']}")
    print(f"optimizer_state_empty={smoke['optimizer_state_empty']} optimizer_step_called={smoke['optimizer_step_called']}")
    print(f"report_written={REPORT_PATH}")
    print("report_verification=PASSED")


if __name__ == "__main__":
    main()

"""
Part B Stage 3 - Task 17: define and verify the neural-network architecture.

This script reuses the fitted Stage 2 preprocessing exactly as saved (no refit),
instantiates the ``CancelMLP`` challenger, verifies its parameter count two ways,
runs a gradient-free forward-pass smoke test, and writes the Task 17 report
section idempotently.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from neural_challenger import CancelMLP  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
ETA_MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
TASK12_JSON = REPO_ROOT / "experiments" / "task12_cv_comparison.json"
REPORT_PATH = REPO_ROOT / "reports" / "partB_neural_challenger.md"

TARGET = "cancelled"
SEED = 42
SAMPLE_INDICES = [0, 1, 2, 3, 4]
EXPECTED_TRAIN_ROWS = 9568
EXPECTED_FEATURE_COUNT = 32
EXPECTED_TOTAL_32 = 4417
PROHIBITED = [
    "refund_issued",
    "delivery_time_min",
    "cancelled",
    "order_id",
    "customer_id",
    "is_value_outlier",
]

TASK17_MARKER = "## Task 17 - Neural-network architecture"
REPORT_TITLE = "# Part B Stage 3 - Neural-network challenger"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_transformed_training_data() -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Extract fitted preprocessing from the Stage 2 pipeline and transform train."""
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

    train = pd.read_csv(TRAIN_PATH)
    assert len(train) == EXPECTED_TRAIN_ROWS
    assert TARGET in train.columns

    raw_features = train.drop(columns=[TARGET])
    transformed = fitted_preprocessing.transform(raw_features)
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    matrix = np.asarray(transformed, dtype=np.float64)

    feature_names = cancel_pipeline.named_steps[
        "preprocess"
    ].get_feature_names_out().tolist()

    assert matrix.shape == (EXPECTED_TRAIN_ROWS, len(feature_names))
    assert np.isfinite(matrix).all()
    assert np.isfinite(matrix.astype(np.float32)).all()
    joined = " ".join(feature_names)
    prohibited_found = [name for name in PROHIBITED if name in joined]
    assert not prohibited_found, prohibited_found
    return train, matrix, feature_names


def manual_parameter_counts(input_dim: int) -> list[dict]:
    """Return formula-based trainable parameter counts for each component."""
    return [
        {"component": "Linear 1", "formula": f"{input_dim}*64 + 64", "count": input_dim * 64 + 64},
        {"component": "BatchNorm 1", "formula": "2*64", "count": 2 * 64},
        {"component": "Linear 2", "formula": "64*32 + 32", "count": 64 * 32 + 32},
        {"component": "BatchNorm 2", "formula": "2*32", "count": 2 * 32},
        {"component": "Output", "formula": "32*1 + 1", "count": 32 * 1 + 1},
    ]


def build_model(input_dim: int) -> CancelMLP:
    torch.manual_seed(SEED)
    return CancelMLP(input_dim)


def grouped_module_parameter_counts(model: CancelMLP) -> dict[str, int]:
    modules = {
        "Linear 1": model.fc1,
        "BatchNorm 1": model.bn1,
        "Linear 2": model.fc2,
        "BatchNorm 2": model.bn2,
        "Output": model.out,
    }
    return {
        name: int(sum(p.numel() for p in module.parameters()))
        for name, module in modules.items()
    }


def architecture_rows(input_dim: int) -> list[dict]:
    return [
        {"order": 1, "layer": "Linear", "configuration": f"in={input_dim}, out=64, bias=True", "output_shape": "(batch, 64)"},
        {"order": 2, "layer": "BatchNorm1d", "configuration": "64 features, affine=True", "output_shape": "(batch, 64)"},
        {"order": 3, "layer": "ReLU", "configuration": "inplace=False", "output_shape": "(batch, 64)"},
        {"order": 4, "layer": "Linear", "configuration": "in=64, out=32, bias=True", "output_shape": "(batch, 32)"},
        {"order": 5, "layer": "BatchNorm1d", "configuration": "32 features, affine=True", "output_shape": "(batch, 32)"},
        {"order": 6, "layer": "ReLU", "configuration": "inplace=False", "output_shape": "(batch, 32)"},
        {"order": 7, "layer": "Linear", "configuration": "in=32, out=1, bias=True", "output_shape": "(batch, 1)"},
    ]


def verify_forward_pass(model: CancelMLP, matrix: np.ndarray) -> dict:
    sample_matrix = np.asarray(matrix[SAMPLE_INDICES], dtype=np.float32)
    input_tensor = torch.from_numpy(sample_matrix)
    assert input_tensor.shape == (5, EXPECTED_FEATURE_COUNT)
    assert input_tensor.dtype == torch.float32

    model.eval()
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    with torch.no_grad():
        assert torch.is_grad_enabled() is False
        logits = model(input_tensor)
        grad_disabled = torch.is_grad_enabled() is False

    assert logits.shape == (5, 1)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert logits.requires_grad is False
    assert grad_disabled
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]), f"parameter changed: {name}"

    return {
        "row_indices": SAMPLE_INDICES,
        "input_shape": list(input_tensor.shape),
        "input_dtype": str(input_tensor.dtype),
        "output_shape": list(logits.shape),
        "logits": [float(value) for value in logits.flatten()],
        "grad_disabled": grad_disabled,
        "parameters_unchanged": True,
    }


def render_task17_section(res: dict) -> str:
    lines: list[str] = []
    lines.append(TASK17_MARKER)
    lines.append("")
    lines.append("### Purpose")
    lines.append("")
    lines.append("Task 17 defines a separate PyTorch neural-network challenger for the Stage 2 cancellation-risk task. The network consumes the exact fitted Stage 2 preprocessing output and is evaluated only as a challenger; the official cancellation classifier remains the Task 12/16 `LogisticRegression()` pipeline with the frozen 0.09 threshold. No training is performed in Task 17.")
    lines.append("")
    lines.append("### Existing Stage 2 comparison-model reference")
    lines.append("")
    lines.append("| Item | Frozen value |")
    lines.append("| --- | --- |")
    lines.append("| Selected approach | `A_logreg_default` (`LogisticRegression()` with default settings) |")
    lines.append(f"| Mean CV PR-AUC | `{res['stage2']['mean_cv_pr_auc']:.12f}` |")
    lines.append(f"| Test PR-AUC (Stage 2 reporting figure, not recomputed here) | `{res['stage2']['test_pr_auc']:.12f}` |")
    lines.append(f"| Frozen cost-optimised threshold | `{res['stage2']['threshold']:.2f}` |")
    lines.append("")
    lines.append("The neural network is a challenger and does not replace that classifier.")
    lines.append("")
    lines.append("### Environment")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Python | `{res['environment']['python']}` |")
    lines.append(f"| PyTorch | `{res['environment']['torch']}` |")
    lines.append(f"| Device | `cpu` |")
    lines.append(f"| CUDA available | `{res['environment']['cuda_available']}` |")
    lines.append(f"| NumPy | `{res['environment']['numpy']}` |")
    lines.append("| Installation | `pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu` |")
    lines.append("")
    lines.append("### Fitted preprocessing extraction")
    lines.append("")
    lines.append("The trusted Stage 2 artefact is loaded and its fitted feature-engineering plus preprocessing steps are reused without refitting:")
    lines.append("")
    lines.append("```python")
    lines.append("cancel_pipeline = joblib.load('models/cancel_pipeline.joblib')")
    lines.append("fitted_preprocessing = cancel_pipeline[:-1]  # steps: features, preprocess")
    lines.append("Xt = fitted_preprocessing.transform(train.drop(columns=['cancelled']))")
    lines.append("```")
    lines.append("")
    lines.append(f"The transformed training matrix is `{tuple(res['preprocessing']['train_shape'])}` with dtype float64 for verification and float32 for PyTorch. All values are finite, the row count is 9568, and no prohibited feature (`refund_issued`, `delivery_time_min`, `cancelled`, `order_id`, `customer_id`, `is_value_outlier`) appears in the 32 transformed feature names.")
    lines.append("")
    lines.append("### Actual input feature count")
    lines.append("")
    lines.append(f"The neural-network input dimension is derived from the fitted preprocessing output: **{res['input_dim']}** features.")
    lines.append("")
    lines.append("| # | Transformed feature name |")
    lines.append("| ---: | --- |")
    for index, name in enumerate(res["feature_names"], start=1):
        lines.append(f"| {index} | `{name}` |")
    lines.append("")
    lines.append("### Architecture")
    lines.append("")
    lines.append("| Order | Layer | Configuration | Output shape |")
    lines.append("| ---: | --- | --- | --- |")
    for row in res["architecture"]:
        lines.append(f"| {row['order']} | {row['layer']} | `{row['configuration']}` | `{row['output_shape']}` |")
    lines.append("")
    lines.append("Batch normalisation is placed immediately after each hidden linear layer and before its ReLU (`Linear -> BatchNorm1d -> ReLU`, twice). Both BatchNorm layers use `affine=True`, so scale and shift are trainable. The output layer is a plain linear layer with neither batch normalisation nor a ReLU, and `forward` returns raw logits.")
    lines.append("")
    lines.append("### Initialisation")
    lines.append("")
    lines.append("| Component | Weight initialisation | Bias initialisation |")
    lines.append("| --- | --- | --- |")
    lines.append("| Linear 1, Linear 2, Output | `nn.init.kaiming_normal_(weight, mode='fan_in', nonlinearity='relu')` | `nn.init.zeros_(bias)` |")
    lines.append("| BatchNorm 1, BatchNorm 2 | `nn.init.ones_(weight)` | `nn.init.zeros_(bias)` |")
    lines.append("")
    lines.append("He (Kaiming) normal initialisation with `mode='fan_in'` and `nonlinearity='relu'` is the standard choice for ReLU networks: it draws each weight from a zero-mean normal distribution scaled to preserve activation variance through the rectifier, which reduces vanishing or exploding signals. Seed 42 is set before construction for reproducible verification.")
    lines.append("")
    lines.append("### Raw-logit output")
    lines.append("")
    lines.append("`forward` returns logits of shape `(batch_size, 1)` and deliberately applies no sigmoid. Later tasks can feed these logits directly to `BCEWithLogitsLoss`, which combines a sigmoid with binary cross-entropy in a numerically stable way. The logits shown below are therefore unnormalised and are not probabilities.")
    lines.append("")
    lines.append("### Manual parameter count")
    lines.append("")
    lines.append("| Component | Trainable-parameter formula | Count |")
    lines.append("| --- | --- | ---: |")
    for row in res["manual_counts"]:
        lines.append(f"| {row['component']} | `{row['formula']}` | {row['count']} |")
    lines.append(f"| **Total** | sum of the components above | **{res['manual_total']}** |")
    lines.append("")
    lines.append("The manual formulas count linear weights and biases plus BatchNorm scale and shift. BatchNorm running statistics (`running_mean`, `running_var`, `num_batches_tracked`) are buffers, not trainable parameters, so they are excluded.")
    lines.append("")
    lines.append("### Named parameters")
    lines.append("")
    lines.append("| Parameter | Shape | Count |")
    lines.append("| --- | --- | ---: |")
    for row in res["named_parameters"]:
        lines.append(f"| `{row['name']}` | `{row['shape']}` | {row['count']} |")
    lines.append("")
    lines.append("### Parameter-count equality")
    lines.append("")
    lines.append(f"- Manual total: **{res['manual_total']}**.")
    lines.append(f"- PyTorch total (`sum(p.numel() for p in model.parameters())`): **{res['actual_total']}**.")
    lines.append(f"- Equality assertion: **{'PASSED' if res['counts_equal'] else 'FAILED'}** (manual total == PyTorch total).")
    if res["input_dim"] == EXPECTED_FEATURE_COUNT:
        lines.append(f"- Expected total for {EXPECTED_FEATURE_COUNT} input features: **{EXPECTED_TOTAL_32}**; matches: **{'YES' if res['manual_total'] == EXPECTED_TOTAL_32 else 'NO'}**.")
    lines.append("")
    lines.append("### Forward-pass smoke verification")
    lines.append("")
    lines.append("Five deterministically selected real transformed training observations were passed through the untrained model with `model.eval()` and `torch.no_grad()`:")
    lines.append("")
    lines.append("| Check | Result |")
    lines.append("| --- | --- |")
    lines.append(f"| Training row indices | `{res['forward']['row_indices']}` |")
    lines.append(f"| Input shape | `{tuple(res['forward']['input_shape'])}` |")
    lines.append(f"| Input dtype | `{res['forward']['input_dtype']}` |")
    lines.append(f"| Output shape | `{tuple(res['forward']['output_shape'])}` |")
    lines.append(f"| All logits finite | `True` |")
    lines.append(f"| Gradient tracking disabled | `{res['forward']['grad_disabled']}` |")
    lines.append(f"| Model parameters unchanged | `{res['forward']['parameters_unchanged']}` |")
    lines.append("")
    lines.append("| Training row index | Raw logit |")
    lines.append("| ---: | ---: |")
    for index, logit in zip(res["forward"]["row_indices"], res["forward"]["logits"]):
        lines.append(f"| {index} | {logit:.12f} |")
    lines.append("")
    lines.append("These logits come from an untrained randomly initialised model. They are not meaningful cancellation predictions and no performance is evaluated.")
    lines.append("")
    lines.append("### No training in Task 17")
    lines.append("")
    lines.append("Task 17 only defines the architecture and verifies parameter counts and a forward pass. No optimiser, loss, DataLoader, training loop, scheduler, early stopping, checkpoint or test-set evaluation is part of this task.")
    lines.append("")
    lines.append("### Completed artefacts unchanged")
    lines.append("")
    lines.append("The Stage 2 pipelines, threshold, datasets and completed reports were only read. Integrity hashes observed during Task 17:")
    lines.append("")
    lines.append("| Artefact | SHA-256 |")
    lines.append("| --- | --- |")
    for row in res["artifact_hashes"]:
        lines.append(f"| `{row['path']}` | `{row['sha256']}` |")
    lines.append("")
    lines.append("`data/test.csv` was not loaded or evaluated in Task 17. No existing model was retrained and `README.md` was not modified.")
    lines.append("")
    lines.append("### Concept notes")
    lines.append("")
    lines.append("- **Why He initialisation for ReLU networks:** ReLU layers discard negative activations, roughly halving the variance that passes through. He initialisation compensates by scaling weights with the fan-in, keeping forward-activation and backward-gradient variance stable so deep ReLU stacks train reliably.")
    lines.append("- **What batch normalisation does:** it standardises each mini-batch's hidden activations (subtracting the batch mean and dividing by the batch standard deviation), then applies a learnable scale and shift. This stabilises and speeds training; at inference it uses running statistics accumulated during training.")
    lines.append("- **Why running statistics are not trainable parameters:** `running_mean` and `running_var` are updated by a fixed moving-average rule during forward passes and `num_batches_tracked` is a counter. They are stored as buffers, are not optimised by gradient descent, and therefore are not counted by `model.parameters()`.")
    lines.append("- **Why raw logits later:** with `BCEWithLogitsLoss`, the sigmoid is fused into the loss, avoiding separate sigmoid-then-log steps that can overflow or underflow. Keeping `forward` logit-only also preserves a single stable training path and leaves probability conversion to inference time.")
    lines.append("")
    lines.append("### Reproducibility (Task 17)")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_neural_architecture.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_neural_architecture.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def upsert_task17_section(report_path: Path, section: str) -> None:
    """Insert or replace only the Task 17 level-two section, preserving others."""
    report_path = Path(report_path)
    if not report_path.exists():
        report_path.write_text(REPORT_TITLE + "\n\n" + section.rstrip() + "\n", encoding="utf-8")
        return

    text = report_path.read_text(encoding="utf-8")
    if TASK17_MARKER in text:
        start = text.index(TASK17_MARKER)
        remainder = text[start + len(TASK17_MARKER):]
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
        "Purpose",
        "A_logreg_default",
        "0.265118297854",
        "0.329525204720",
        "0.09",
        "torch==2.15.0+cpu",
        "fitted_preprocessing = cancel_pipeline[:-1]",
        "Actual input feature count",
        "Architecture",
        "BatchNorm1d",
        "He (Kaiming) normal initialisation",
        "Raw-logit output",
        "Manual parameter count",
        "2112",
        "128",
        "2080",
        "64",
        "33",
        "4417",
        "sum(p.numel() for p in model.parameters())",
        "Equality assertion: **PASSED**",
        "Forward-pass smoke verification",
        "No training in Task 17",
        "Completed artefacts unchanged",
        "data/test.csv",
    ]
    missing = [needle for needle in required if needle not in text]
    assert not missing, f"Task 17 report missing content: {missing}"
    assert text.count(TASK17_MARKER) == 1
    tail = text.split(TASK17_MARKER, 1)[1]
    assert tail.count(TASK17_MARKER) == 0


def main() -> None:
    train, matrix, feature_names = load_transformed_training_data()
    input_dim = int(matrix.shape[1])
    assert input_dim == EXPECTED_FEATURE_COUNT
    assert matrix.shape == (EXPECTED_TRAIN_ROWS, input_dim)

    model = build_model(input_dim)
    manual_counts = manual_parameter_counts(input_dim)
    manual_total = int(sum(row["count"] for row in manual_counts))
    actual_total = int(sum(p.numel() for p in model.parameters()))
    assert manual_total == actual_total, (manual_total, actual_total)

    module_counts = grouped_module_parameter_counts(model)
    for row in manual_counts:
        assert module_counts[row["component"]] == row["count"], (
            row["component"],
            module_counts[row["component"]],
            row["count"],
        )
    if input_dim == EXPECTED_FEATURE_COUNT:
        assert manual_total == EXPECTED_TOTAL_32, (manual_total, EXPECTED_TOTAL_32)

    named_parameters = [
        {
            "name": name,
            "shape": str(tuple(parameter.shape)),
            "count": int(parameter.numel()),
        }
        for name, parameter in model.named_parameters()
    ]
    assert sum(row["count"] for row in named_parameters) == actual_total

    forward = verify_forward_pass(model, matrix)

    task12 = json.loads(TASK12_JSON.read_text(encoding="utf-8"))
    threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    stage2 = {
        "mean_cv_pr_auc": float(task12["winner"]["mean_pr_auc"]),
        "test_pr_auc": 0.329525204720,
        "threshold": float(threshold["threshold"]),
    }
    assert abs(stage2["mean_cv_pr_auc"] - 0.265118297854) < 1e-9
    assert abs(stage2["threshold"] - 0.09) < 1e-12

    artifact_hashes = [
        {"path": "models/cancel_pipeline.joblib", "sha256": sha256_file(MODEL_PATH)},
        {"path": "models/cancel_threshold.json", "sha256": sha256_file(THRESHOLD_PATH)},
        {"path": "models/eta_pipeline.joblib", "sha256": sha256_file(ETA_MODEL_PATH)},
    ]

    result = {
        "input_dim": input_dim,
        "feature_names": feature_names,
        "preprocessing": {"train_shape": list(matrix.shape)},
        "architecture": architecture_rows(input_dim),
        "manual_counts": manual_counts,
        "manual_total": manual_total,
        "actual_total": actual_total,
        "counts_equal": manual_total == actual_total,
        "named_parameters": named_parameters,
        "module_counts": module_counts,
        "forward": forward,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "numpy": np.__version__,
        },
        "stage2": stage2,
        "artifact_hashes": artifact_hashes,
        "train_rows": int(len(train)),
    }

    section = render_task17_section(result)
    upsert_task17_section(REPORT_PATH, section)
    verify_report(REPORT_PATH)

    print("=== Part B Stage 3 Task 17: neural-network architecture ===")
    print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()} device=cpu")
    print(f"fitted_preprocessing_steps={['features', 'preprocess']}")
    print(f"transformed_train_shape={tuple(matrix.shape)} input_dim={input_dim}")
    print(f"feature_names={feature_names}")
    print("manual_layer_counts:")
    for row in manual_counts:
        print(f"  {row['component']}: {row['formula']} = {row['count']}")
    print(f"manual_total={manual_total}")
    print(f"pytorch_total={actual_total}")
    print(f"parameter_count_equal={manual_total == actual_total}")
    if input_dim == EXPECTED_FEATURE_COUNT:
        print(f"expected_total_{EXPECTED_FEATURE_COUNT}={EXPECTED_TOTAL_32} matches={manual_total == EXPECTED_TOTAL_32}")
    print("named_parameters:")
    for row in named_parameters:
        print(f"  {row['name']}: shape={row['shape']} count={row['count']}")
    print(f"forward_input_shape={tuple(forward['input_shape'])} dtype={forward['input_dtype']}")
    print(f"forward_output_shape={tuple(forward['output_shape'])} grad_disabled={forward['grad_disabled']} params_unchanged={forward['parameters_unchanged']}")
    for index, logit in zip(forward["row_indices"], forward["logits"]):
        print(f"  row {index} logit={logit:.12f}")
    print(f"report_written={REPORT_PATH}")
    print("report_verification=PASSED")


if __name__ == "__main__":
    main()

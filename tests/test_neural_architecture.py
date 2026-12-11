"""
Focused checks for Part B Stage 3 Task 17: neural-network architecture.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe tests\\test_neural_architecture.py

The functions are named ``test_*`` so pytest can also collect them, but the file
has no third-party test dependency: ``main`` runs the assertions directly.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from neural_challenger import CancelMLP  # noqa: E402
from partB_neural_architecture import (  # noqa: E402
    TASK17_MARKER,
    upsert_task17_section,
)

MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
ETA_MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
TASK12_JSON = REPO_ROOT / "experiments" / "task12_cv_comparison.json"
REPORT_PATH = REPO_ROOT / "reports" / "partB_neural_challenger.md"
TRAIN_PATH = REPO_ROOT / "data" / "train.csv"

EXPECTED_INPUT_DIM = 32
EXPECTED_TOTAL = 4417
SEED = 42
SAMPLE_INDICES = [0, 1, 2, 3, 4]

EXPECTED_HASHES = {
    MODEL_PATH: "ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab",
    THRESHOLD_PATH: "76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27",
    ETA_MODEL_PATH: "cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0",
}


@lru_cache(maxsize=1)
def _handoff():
    pipe = joblib.load(MODEL_PATH)
    preprocessing = pipe[:-1]
    train = pd.read_csv(TRAIN_PATH)
    transformed = preprocessing.transform(train.drop(columns=["cancelled"]))
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    matrix = np.asarray(transformed, dtype=np.float64)
    names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    return pipe, matrix, names


def _model() -> CancelMLP:
    torch.manual_seed(SEED)
    return CancelMLP(EXPECTED_INPUT_DIM)


def _sample_tensor() -> torch.Tensor:
    _, matrix, _ = _handoff()
    return torch.from_numpy(np.asarray(matrix[SAMPLE_INDICES], dtype=np.float32))


def test_cancel_mlp_subclasses_module():
    model = _model()
    assert isinstance(model, nn.Module)
    assert isinstance(model, CancelMLP)


def test_input_dimension_derived_from_fitted_preprocessing():
    _, matrix, names = _handoff()
    assert matrix.shape == (9568, EXPECTED_INPUT_DIM)
    assert len(names) == EXPECTED_INPUT_DIM
    assert matrix.shape[1] == EXPECTED_INPUT_DIM
    model = CancelMLP(int(matrix.shape[1]))
    assert model.fc1.in_features == EXPECTED_INPUT_DIM


def test_exact_architecture_and_order():
    model = _model()
    children = list(model.children())
    expected_types = [
        nn.Linear,
        nn.BatchNorm1d,
        nn.ReLU,
        nn.Linear,
        nn.BatchNorm1d,
        nn.ReLU,
        nn.Linear,
    ]
    assert [type(child) for child in children] == expected_types

    fc1, bn1, relu1, fc2, bn2, relu2, out = children
    assert (fc1.in_features, fc1.out_features, fc1.bias is not None) == (EXPECTED_INPUT_DIM, 64, True)
    assert (bn1.num_features, bn1.affine) == (64, True)
    assert isinstance(relu1, nn.ReLU)
    assert (fc2.in_features, fc2.out_features, fc2.bias is not None) == (64, 32, True)
    assert (bn2.num_features, bn2.affine) == (32, True)
    assert isinstance(relu2, nn.ReLU)
    assert (out.in_features, out.out_features, out.bias is not None) == (32, 1, True)


def test_batch_normalization_placement_and_no_output_activation():
    model = _model()
    assert isinstance(model.fc1, nn.Linear)
    assert isinstance(model.bn1, nn.BatchNorm1d)
    assert isinstance(model.relu1, nn.ReLU)
    assert isinstance(model.fc2, nn.Linear)
    assert isinstance(model.bn2, nn.BatchNorm1d)
    assert isinstance(model.relu2, nn.ReLU)
    assert isinstance(model.out, nn.Linear)

    forbidden_after_output = [nn.BatchNorm1d, nn.ReLU, nn.Sigmoid, nn.Softmax, nn.Tanh]
    assert not any(isinstance(child, tuple(forbidden_after_output)) for child in model.out.children())
    assert not any(
        isinstance(module, (nn.Sigmoid, nn.Softmax)) for module in model.modules()
    )

    model.eval()
    x = _sample_tensor()
    with torch.no_grad():
        manual = model.out(model.relu2(model.bn2(model.fc2(model.relu1(model.bn1(model.fc1(x)))))))
    assert torch.equal(model(x), manual)


def test_he_initialization_is_explicit_for_all_linear_layers():
    torch.manual_seed(SEED)
    model = CancelMLP(EXPECTED_INPUT_DIM)

    torch.manual_seed(SEED)
    nn.Linear(EXPECTED_INPUT_DIM, 64)
    nn.Linear(64, 32)
    nn.Linear(32, 1)
    expected = []
    for shape in [(64, EXPECTED_INPUT_DIM), (32, 64), (1, 32)]:
        weight = torch.empty(*shape)
        nn.init.kaiming_normal_(weight, mode="fan_in", nonlinearity="relu")
        expected.append(weight)

    assert torch.equal(model.fc1.weight, expected[0])
    assert torch.equal(model.fc2.weight, expected[1])
    assert torch.equal(model.out.weight, expected[2])


def test_bias_and_batch_norm_initialization():
    model = _model()
    for linear in (model.fc1, model.fc2, model.out):
        assert torch.count_nonzero(linear.bias) == 0
    for batch_norm in (model.bn1, model.bn2):
        assert torch.equal(batch_norm.weight, torch.ones_like(batch_norm.weight))
        assert torch.equal(batch_norm.bias, torch.zeros_like(batch_norm.bias))
        assert torch.equal(batch_norm.running_mean, torch.zeros_like(batch_norm.running_mean))
        assert torch.equal(batch_norm.running_var, torch.ones_like(batch_norm.running_var))
        assert int(batch_norm.num_batches_tracked) == 0


def test_manual_and_pytorch_parameter_counts_match():
    model = _model()
    d = EXPECTED_INPUT_DIM
    manual = (d * 64 + 64) + (2 * 64) + (64 * 32 + 32) + (2 * 32) + (32 * 1 + 1)
    actual = int(sum(parameter.numel() for parameter in model.parameters()))
    assert manual == actual
    assert actual == EXPECTED_TOTAL

    module_counts = {
        "fc1": sum(p.numel() for p in model.fc1.parameters()),
        "bn1": sum(p.numel() for p in model.bn1.parameters()),
        "fc2": sum(p.numel() for p in model.fc2.parameters()),
        "bn2": sum(p.numel() for p in model.bn2.parameters()),
        "out": sum(p.numel() for p in model.out.parameters()),
    }
    assert module_counts == {"fc1": 2112, "bn1": 128, "fc2": 2080, "bn2": 64, "out": 33}
    assert sum(module_counts.values()) == EXPECTED_TOTAL


def test_forward_pass_shape_finite_logits_and_gradient_free():
    model = _model()
    model.eval()
    x = _sample_tensor()
    assert x.shape == (5, EXPECTED_INPUT_DIM)
    assert x.dtype == torch.float32

    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    with torch.no_grad():
        assert torch.is_grad_enabled() is False
        logits = model(x)
        inside_no_grad = torch.is_grad_enabled() is False

    assert logits.shape == (5, 1)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert logits.requires_grad is False
    assert inside_no_grad
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_seed_based_initialization_reproducibility():
    first = _model()
    second = _model()
    for (name_a, value_a), (name_b, value_b) in zip(
        first.state_dict().items(), second.state_dict().items()
    ):
        assert name_a == name_b
        assert torch.equal(value_a, value_b)


def test_existing_fitted_preprocessing_and_artifacts_preserved():
    pipe, matrix, names = _handoff()
    assert [name for name, _ in pipe.steps] == ["features", "preprocess", "model"]
    assert isinstance(pipe.named_steps["model"], LogisticRegression)
    assert pipe.named_steps["model"].get_params()["class_weight"] is None
    assert matrix.shape == (9568, EXPECTED_INPUT_DIM)
    assert np.isfinite(matrix).all()
    joined = " ".join(names)
    for forbidden in ["refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id"]:
        assert forbidden not in joined

    threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    assert abs(float(threshold["threshold"]) - 0.09) < 1e-12
    assert threshold["model"] == "LogisticRegression() [A_logreg_default]"
    task12 = json.loads(TASK12_JSON.read_text(encoding="utf-8"))
    assert task12["winner"]["approach"] == "A_logreg_default"
    assert abs(float(task12["winner"]["mean_pr_auc"]) - 0.265118297854) < 1e-9

    for path, expected in EXPECTED_HASHES.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected


def test_task17_report_content_and_idempotency():
    text = REPORT_PATH.read_text(encoding="utf-8")
    for needle in [
        TASK17_MARKER,
        "A_logreg_default",
        "0.265118297854",
        "0.329525204720",
        "torch==2.15.0+cpu",
        "fitted_preprocessing = cancel_pipeline[:-1]",
        "Actual input feature count",
        "Architecture",
        "He (Kaiming) normal initialisation",
        "Raw-logit output",
        "Manual parameter count",
        "2112",
        "128",
        "2080",
        "33",
        "4417",
        "sum(p.numel() for p in model.parameters())",
        "Equality assertion: **PASSED**",
        "Forward-pass smoke verification",
        "No training in Task 17",
        "Completed artefacts unchanged",
    ]:
        assert needle in text
    assert text.count(TASK17_MARKER) == 1

    with tempfile.TemporaryDirectory() as tmp:
        temp_report = Path(tmp) / "report.md"
        temp_report.write_text(
            "# Part B Stage 3 - Neural-network challenger\n\n"
            + TASK17_MARKER
            + "\n\nold content\n\n## Task 18 - Future section\n\nkeep this section\n",
            encoding="utf-8",
        )
        upsert_task17_section(temp_report, TASK17_MARKER + "\n\nfirst update\n")
        upsert_task17_section(temp_report, TASK17_MARKER + "\n\nsecond update\n")
        updated = temp_report.read_text(encoding="utf-8")
        assert updated.count(TASK17_MARKER) == 1
        assert "second update" in updated
        assert "first update" not in updated
        assert "old content" not in updated
        assert "## Task 18 - Future section" in updated
        assert "keep this section" in updated


def main() -> None:
    checks = [
        test_cancel_mlp_subclasses_module,
        test_input_dimension_derived_from_fitted_preprocessing,
        test_exact_architecture_and_order,
        test_batch_normalization_placement_and_no_output_activation,
        test_he_initialization_is_explicit_for_all_linear_layers,
        test_bias_and_batch_norm_initialization,
        test_manual_and_pytorch_parameter_counts_match,
        test_forward_pass_shape_finite_logits_and_gradient_free,
        test_seed_based_initialization_reproducibility,
        test_existing_fitted_preprocessing_and_artifacts_preserved,
        test_task17_report_content_and_idempotency,
    ]
    for check in checks:
        check()
        print(f"PASS {check.__name__}")
    print(f"\nAll {len(checks)} neural-architecture checks passed.")


if __name__ == "__main__":
    main()

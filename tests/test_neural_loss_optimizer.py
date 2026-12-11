"""
Focused checks for Part B Stage 3 Task 18: weighted BCE and Adam.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe tests\\test_neural_loss_optimizer.py

The functions are named ``test_*`` so pytest can also collect them, but the file
has no third-party test dependency: ``main`` runs the assertions directly.
"""

from __future__ import annotations

import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from neural_challenger import (  # noqa: E402
    CancelMLP,
    build_adam_optimizer,
    build_weighted_bce_loss,
    compute_pos_weight,
)
from partB_neural_loss_optimizer import (  # noqa: E402
    EXPECTED_NEGATIVES,
    EXPECTED_PARAMETER_COUNT,
    EXPECTED_POSITIVES,
    EXPECTED_TRAIN_ROWS,
    EXPECTED_WEIGHT,
    LOSS_TOLERANCE,
    NUMERIC_POS_WEIGHT,
    REPORT_PATH,
    TASK17_MARKER,
    TASK18_MARKER,
    load_training_data,
    run_integration_smoke_check,
    run_numerical_loss_verification,
    upsert_task18_section,
    verify_report,
)


@lru_cache(maxsize=1)
def _training_data():
    return load_training_data()


@lru_cache(maxsize=1)
def _smoke_result():
    train, labels = _training_data()
    return run_integration_smoke_check(train, labels, EXPECTED_WEIGHT)


@lru_cache(maxsize=1)
def _numeric_result():
    return run_numerical_loss_verification()


def test_positive_class_weight_uses_training_label_counts():
    train, labels = _training_data()
    assert len(train) == EXPECTED_TRAIN_ROWS
    assert int(np.count_nonzero(labels == 0)) == EXPECTED_NEGATIVES
    assert int(np.count_nonzero(labels == 1)) == EXPECTED_POSITIVES

    weight = compute_pos_weight(labels)
    independent = int((labels == 0).sum()) / int((labels == 1).sum())
    assert abs(weight - EXPECTED_WEIGHT) <= 1e-12
    assert abs(weight - independent) <= 1e-15


def test_invalid_labels_are_rejected():
    invalid = [
        np.array([], dtype=np.int64),
        np.array([0, 0, 0], dtype=np.int64),
        np.array([1, 1, 1], dtype=np.int64),
        np.array([0, 2], dtype=np.int64),
        np.array([0.0, 0.5], dtype=np.float64),
        np.array([0.0, np.nan], dtype=np.float64),
        torch.tensor([], dtype=torch.float32),
        torch.tensor([0, 0], dtype=torch.float32),
        torch.tensor([1, 1], dtype=torch.float32),
        torch.tensor([0, 2], dtype=torch.float32),
    ]
    for labels in invalid:
        try:
            compute_pos_weight(labels)
        except ValueError:
            continue
        raise AssertionError(f"invalid labels were accepted: {labels!r}")


def test_weight_is_derived_from_supplied_labels():
    cases = [
        (np.array([0, 0, 0, 1], dtype=np.int64), 3.0),
        (torch.tensor([0, 0, 1, 1], dtype=torch.float32), 1.0),
        (np.array([[0], [1], [1]], dtype=np.int64), 0.5),
        (torch.tensor([0, 0, 0, 0, 1], dtype=torch.float32), 4.0),
    ]
    for labels, expected in cases:
        assert abs(compute_pos_weight(labels) - expected) <= 1e-12


def test_weighted_loss_configuration():
    loss = build_weighted_bce_loss(EXPECTED_WEIGHT)
    assert isinstance(loss, nn.BCEWithLogitsLoss)
    assert loss.pos_weight.shape == (1,)
    assert loss.pos_weight.dtype == torch.float32
    assert loss.pos_weight.device.type == "cpu"
    assert loss.reduction == "mean"
    assert torch.isclose(
        loss.pos_weight,
        torch.tensor([EXPECTED_WEIGHT], dtype=torch.float32),
        rtol=0.0,
        atol=1e-6,
    ).all()

    none_loss = build_weighted_bce_loss(EXPECTED_WEIGHT, reduction="none")
    assert none_loss.reduction == "none"
    for bad_weight in [0.0, -1.0, float("nan"), float("inf")]:
        try:
            build_weighted_bce_loss(bad_weight)
        except ValueError:
            continue
        raise AssertionError(f"invalid weight was accepted: {bad_weight!r}")
    try:
        build_weighted_bce_loss(torch.tensor([1.0, 2.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("multi-value pos_weight tensor was accepted")


def test_manual_and_pytorch_loss_agreement():
    result = _numeric_result()
    assert set(result["targets"]) == {0.0, 1.0}
    assert abs(result["unweighted"] - result["manual_unweighted"]) <= LOSS_TOLERANCE
    assert abs(result["weighted"] - result["manual_weighted"]) <= LOSS_TOLERANCE
    assert result["unweighted_abs_diff"] <= LOSS_TOLERANCE
    assert result["weighted_abs_diff"] <= LOSS_TOLERANCE
    assert result["manual_none_max_abs_diff"] <= LOSS_TOLERANCE


def test_positive_and_negative_example_weighting():
    result = _numeric_result()
    assert result["negative_unchanged"] is True
    assert result["positive_scaled"] is True
    negative_base = np.asarray(result["negative_losses"], dtype=np.float64)
    negative_weighted = np.asarray(
        result["weighted_negative_losses"], dtype=np.float64
    )
    positive_base = np.asarray(result["positive_losses"], dtype=np.float64)
    positive_weighted = np.asarray(
        result["weighted_positive_losses"], dtype=np.float64
    )
    assert np.allclose(
        negative_weighted, negative_base, rtol=0.0, atol=LOSS_TOLERANCE
    )
    assert np.allclose(
        positive_weighted,
        positive_base * NUMERIC_POS_WEIGHT,
        rtol=0.0,
        atol=LOSS_TOLERANCE,
    )
    assert result["negative_max_abs_diff"] <= LOSS_TOLERANCE
    assert result["positive_max_abs_diff"] <= LOSS_TOLERANCE


def test_adam_configuration_and_parameter_coverage():
    torch.manual_seed(42)
    model = CancelMLP(32)
    optimizer = build_adam_optimizer(model)
    assert isinstance(optimizer, torch.optim.Adam)
    group = optimizer.param_groups[0]
    assert group["lr"] == 0.001
    assert group["weight_decay"] == 0.0
    assert tuple(group["betas"]) == (0.9, 0.999)
    assert group["eps"] == 1e-8
    assert group["amsgrad"] is False

    model_parameters = list(model.parameters())
    optimizer_parameters = [
        parameter for item in optimizer.param_groups for parameter in item["params"]
    ]
    model_ids = [id(parameter) for parameter in model_parameters]
    optimizer_ids = [id(parameter) for parameter in optimizer_parameters]
    assert len(model_ids) == len(set(model_ids))
    assert len(optimizer_ids) == len(set(optimizer_ids))
    assert optimizer_ids == model_ids
    assert sum(parameter.numel() for parameter in optimizer_parameters) == (
        EXPECTED_PARAMETER_COUNT
    )
    assert len(optimizer.state) == 0


def test_smoke_shapes_finite_loss_and_gradients():
    result = _smoke_result()
    assert result["feature_count"] == 32
    assert result["input_shape"] == [8, 32]
    assert result["input_dtype"] == "torch.float32"
    assert result["target_shape"] == [8, 1]
    assert result["target_dtype"] == "torch.float32"
    assert result["logits_shape"] == [8, 1]
    assert result["logits_dtype"] == "torch.float32"
    assert set(result["sample_labels"]) == {0, 1}
    assert np.isfinite(result["loss"]) and result["loss"] > 0
    assert result["gradient_count"] == 10
    assert result["gradients_finite"] is True
    assert np.isfinite(result["gradient_norm"]) and result["gradient_norm"] > 0
    assert result["parameter_coverage"] is True
    assert result["optimizer_parameter_tensor_count"] == 10
    assert result["optimizer_element_count"] == EXPECTED_PARAMETER_COUNT


def test_smoke_no_parameter_updates_or_optimizer_step():
    result = _smoke_result()
    assert result["parameters_unchanged"] is True
    assert result["optimizer_state_empty"] is True
    assert result["optimizer_step_called"] is False
    assert result["learning_rate"] == 0.001
    assert result["weight_decay"] == 0.0
    assert tuple(result["betas"]) == (0.9, 0.999)
    assert result["eps"] == 1e-8


def test_report_section_preservation_and_idempotency():
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert text.count(TASK17_MARKER) == 1
    assert text.count(TASK18_MARKER) == 1
    assert text.index(TASK17_MARKER) < text.index(TASK18_MARKER)
    verify_report(REPORT_PATH)

    with tempfile.TemporaryDirectory() as tmp:
        temp_report = Path(tmp) / "report.md"
        temp_report.write_text(
            "# Part B Stage 3 - Neural-network challenger\n\n"
            + TASK17_MARKER
            + "\n\nkeep task 17\n\n"
            + TASK18_MARKER
            + "\n\nold task 18\n\n## Task 19 - Future section\n\nkeep task 19\n",
            encoding="utf-8",
        )
        upsert_task18_section(
            temp_report, TASK18_MARKER + "\n\nfirst task 18 update\n"
        )
        first = temp_report.read_text(encoding="utf-8")
        upsert_task18_section(
            temp_report, TASK18_MARKER + "\n\nsecond task 18 update\n"
        )
        second = temp_report.read_text(encoding="utf-8")
        upsert_task18_section(
            temp_report, TASK18_MARKER + "\n\nsecond task 18 update\n"
        )
        third = temp_report.read_text(encoding="utf-8")

        assert second == third
        assert second.count(TASK18_MARKER) == 1
        assert second.count(TASK17_MARKER) == 1
        assert "keep task 17" in second
        assert "keep task 19" in second
        assert "old task 18" not in second
        assert "first task 18 update" not in second
        assert "second task 18 update" in second
        assert second.index(TASK17_MARKER) < second.index(TASK18_MARKER)
        assert second.index(TASK18_MARKER) < second.index(
            "## Task 19 - Future section"
        )


def main() -> None:
    checks = [
        test_positive_class_weight_uses_training_label_counts,
        test_invalid_labels_are_rejected,
        test_weight_is_derived_from_supplied_labels,
        test_weighted_loss_configuration,
        test_manual_and_pytorch_loss_agreement,
        test_positive_and_negative_example_weighting,
        test_adam_configuration_and_parameter_coverage,
        test_smoke_shapes_finite_loss_and_gradients,
        test_smoke_no_parameter_updates_or_optimizer_step,
        test_report_section_preservation_and_idempotency,
    ]
    for check in checks:
        check()
        print(f"PASS {check.__name__}")
    print(f"\nAll {len(checks)} neural loss/optimizer checks passed.")


if __name__ == "__main__":
    main()

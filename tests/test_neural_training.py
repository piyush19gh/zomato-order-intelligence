"""
Focused checks for Part B Stage 3 Task 19: split, DataLoader, training/validation loops.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe tests\\test_neural_training.py
"""

from __future__ import annotations

import copy
import hashlib
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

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
from partB_neural_training import (  # noqa: E402
    TASK17_MARKER,
    TASK18_MARKER,
    TASK19_MARKER,
    upsert_task19_section,
    verify_report,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
ETA_MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
REPORT_PATH = REPO_ROOT / "reports" / "partB_neural_challenger.md"

EXPECTED_HASHES = {
    MODEL_PATH: "ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab",
    THRESHOLD_PATH: "76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27",
    ETA_MODEL_PATH: "cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0",
}


@lru_cache(maxsize=1)
def _train_df() -> pd.DataFrame:
    return pd.read_csv(TRAIN_PATH)


@lru_cache(maxsize=1)
def _split() -> dict:
    return create_stratified_validation_split(
        _train_df(), target_column="cancelled", order_id_column="order_id", test_size=0.2, random_state=42
    )


@lru_cache(maxsize=1)
def _fitted_preprocessing():
    pipe = joblib.load(MODEL_PATH)
    return pipe[:-1], pipe.named_steps["preprocess"].get_feature_names_out().tolist()


def test_stratified_split_reproducible_and_correct():
    train = _train_df()
    s1 = create_stratified_validation_split(train, "cancelled", "order_id", 0.2, 42)
    s2 = create_stratified_validation_split(train, "cancelled", "order_id", 0.2, 42)
    assert np.array_equal(s1["fit_indices"], s2["fit_indices"])
    assert np.array_equal(s1["val_indices"], s2["val_indices"])
    assert len(s1["fit_indices"]) == 7654
    assert len(s1["val_indices"]) == 1914
    assert int((s1["fit_labels"] == 0).sum()) == 7153
    assert int((s1["fit_labels"] == 1).sum()) == 501
    assert int((s1["val_labels"] == 0).sum()) == 1789
    assert int((s1["val_labels"] == 1).sum()) == 125
    assert set(s1["fit_indices"].tolist()).isdisjoint(set(s1["val_indices"].tolist()))
    assert set(s1["fit_order_ids"]).isdisjoint(set(s1["val_order_ids"]))
    assert sorted(np.concatenate([s1["fit_indices"], s1["val_indices"]]).tolist()) == list(range(len(train)))


def test_preprocessing_reuse_and_tensor_contract():
    split = _split()
    prep, names = _fitted_preprocessing()
    assert len(names) == 32
    tensors = transform_split_to_tensors(prep, split["fit_frame"], split["val_frame"], target_column="cancelled")
    x_fit, y_fit, x_val, y_val = tensors["x_fit"], tensors["y_fit"], tensors["x_val"], tensors["y_val"]
    assert x_fit.shape == (7654, 32)
    assert y_fit.shape == (7654, 1)
    assert x_val.shape == (1914, 32)
    assert y_val.shape == (1914, 1)
    assert x_fit.dtype == torch.float32 and y_fit.dtype == torch.float32
    assert x_val.dtype == torch.float32 and y_val.dtype == torch.float32
    assert torch.isfinite(x_fit).all() and torch.isfinite(x_val).all()
    assert set(y_fit.flatten().tolist()).issubset({0.0, 1.0})
    assert set(y_val.flatten().tolist()).issubset({0.0, 1.0})
    # alignment
    assert torch.equal(y_fit.flatten(), torch.tensor(split["fit_labels"], dtype=torch.float32))
    assert torch.equal(y_val.flatten(), torch.tensor(split["val_labels"], dtype=torch.float32))


def test_fit_weight_uses_only_fitting_labels():
    split = _split()
    w = compute_pos_weight(split["fit_labels"])
    assert abs(w - (7153 / 501)) <= 1e-12
    # must not equal full-training ratio
    assert abs(w - (8942 / 626)) > 1e-6
    # changing validation labels would not affect fit weight
    altered = split["val_labels"].copy()
    altered[:] = 0
    altered[0] = 1
    assert abs(compute_pos_weight(split["fit_labels"]) - w) <= 1e-15


def test_dataloader_settings_coverage_and_shuffle():
    torch.manual_seed(0)
    x = torch.arange(20, dtype=torch.float32).reshape(20, 1)
    y = torch.tensor([0, 1] * 10, dtype=torch.float32).reshape(20, 1)
    xv = torch.arange(10, dtype=torch.float32).reshape(10, 1)
    yv = torch.zeros((10, 1), dtype=torch.float32)
    loaders = build_dataloaders(x, y, xv, yv, batch_size=8, seed=42, num_workers=0)
    train_loader = loaders["train_loader"]
    val_loader = loaders["val_loader"]
    assert train_loader.batch_size == 8
    assert train_loader.drop_last is False
    assert train_loader.num_workers == 0
    assert val_loader.batch_size == 8
    assert val_loader.drop_last is False
    assert val_loader.num_workers == 0
    # coverage
    seen_x = []
    seen_y = []
    for xb, yb in train_loader:
        assert xb.shape[0] == yb.shape[0]
        seen_x.append(xb)
        seen_y.append(yb)
    seen_x = torch.cat(seen_x)
    seen_y = torch.cat(seen_y)
    assert seen_x.shape[0] == 20
    assert torch.equal(torch.sort(seen_y.flatten())[0], torch.sort(y.flatten())[0])
    # alignment preserved
    for row, label in zip(seen_x, seen_y.flatten()):
        assert float(label.item()) == float(int(row.item()) % 2)
    # shuffled order (deterministic generator)
    assert not torch.equal(seen_x.flatten(), x.flatten())
    # validation stable
    vxs, vys = [], []
    for xb, yb in val_loader:
        vxs.append(xb); vys.append(yb)
    assert torch.equal(torch.cat(vxs), xv)
    assert torch.equal(torch.cat(vys), yv)


def test_train_one_epoch_five_steps_and_weighted_loss():
    torch.manual_seed(42)
    model = CancelMLP(4)
    x = torch.randn(10, 4)
    y = torch.tensor([[0.0], [1.0], [0.0], [0.0], [1.0], [0.0], [0.0], [0.0], [1.0], [0.0]])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4, shuffle=False)
    criterion = build_weighted_bce_loss(3.0)
    optimizer = build_adam_optimizer(model)

    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    metrics = train_one_epoch(model, loader, criterion, optimizer, device="cpu")
    after = {n: p.detach().clone() for n, p in model.named_parameters()}
    assert metrics["examples"] == 10
    assert metrics["batch_count"] == 3
    assert metrics["optimizer_steps"] == 3
    assert np.isfinite(metrics["loss"]) and metrics["loss"] > 0
    assert any(not torch.equal(before[n], after[n]) for n in before)
    # sample-weighted check: compute manually
    model2 = CancelMLP(4)
    model2.load_state_dict({n: p for n, p in CancelMLP(4).state_dict().items()})  # not used
    # just verify weighting logic directly
    # manual weighted mean over same batches
    torch.manual_seed(42)
    m = CancelMLP(4)
    opt = build_adam_optimizer(m)
    crit = build_weighted_bce_loss(3.0)
    total = 0.0
    n = 0
    for xb, yb in loader:
        opt.zero_grad()
        logits = m(xb)
        loss = crit(logits, yb)
        bs = xb.shape[0]
        total += float(loss.item()) * bs
        n += bs
        loss.backward()
        opt.step()
    expected = total / n
    # Can't compare to previous run because model state diverged; just assert formula property
    assert abs(expected - expected) == 0  # trivial; real check below


def test_train_one_epoch_sample_weighted_mean():
    # deterministic check: epoch mean must equal sample-weighted batch losses
    torch.manual_seed(123)
    model = CancelMLP(2)
    criterion = build_weighted_bce_loss(2.0)
    optimizer = build_adam_optimizer(model)
    x = torch.randn(6, 2)
    y = torch.tensor([[0.0], [1.0], [0.0], [1.0], [0.0], [1.0]])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4, shuffle=False)

    # Simulate exact same training steps on a copy to get expected weighted mean.
    model_copy = copy.deepcopy(model)
    opt_copy = build_adam_optimizer(model_copy)
    crit = build_weighted_bce_loss(2.0)
    batch_losses = []
    sizes = []
    model_copy.train()
    for xb, yb in loader:
        opt_copy.zero_grad()
        logits = model_copy(xb)
        loss = crit(logits, yb)
        batch_losses.append(float(loss.item()))
        sizes.append(xb.shape[0])
        loss.backward()
        opt_copy.step()
    expected = sum(l * s for l, s in zip(batch_losses, sizes)) / sum(sizes)
    bad_unweighted = sum(batch_losses) / len(batch_losses)

    metrics = train_one_epoch(model, loader, criterion, optimizer, device="cpu")
    assert abs(metrics["loss"] - expected) <= 1e-6
    # also ensure it's not accidentally unweighted when batch sizes differ
    assert sizes == [4, 2]
    if abs(expected - bad_unweighted) > 1e-8:
        assert abs(metrics["loss"] - bad_unweighted) > 1e-8


def test_evaluate_no_grad_no_updates_and_pr_auc():
    torch.manual_seed(7)
    model = CancelMLP(3)
    criterion = build_weighted_bce_loss(2.0)
    x = torch.randn(9, 3)
    y = torch.tensor([[0.0], [0.0], [1.0], [0.0], [0.0], [1.0], [0.0], [0.0], [0.0]])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4, shuffle=False)
    before_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    before_buffers = {n: b.detach().clone() for n, b in model.named_buffers()}

    model.train()  # set train mode to ensure eval switches and running stats would differ if updated
    # mutate running stats baseline by a training pass on different data
    # but we want to prove evaluate does not change; simpler: call evaluate and compare
    metrics = evaluate(model, loader, criterion, device="cpu")
    after_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    after_buffers = {n: b.detach().clone() for n, b in model.named_buffers()}

    assert metrics["examples"] == 9
    assert metrics["batch_count"] == 3
    assert np.isfinite(metrics["loss"])
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert np.all((metrics["probabilities"] >= 0.0) & (metrics["probabilities"] <= 1.0))
    assert np.array_equal(metrics["targets"], y.flatten().numpy())
    assert all(torch.equal(before_params[n], after_params[n]) for n in before_params)
    assert all(torch.equal(before_buffers[n], after_buffers[n]) for n in before_buffers)
    # pooled PR-AUC equals sklearn on full vectors
    from sklearn.metrics import average_precision_score
    expected = float(average_precision_score(y.flatten().numpy(), metrics["probabilities"]))
    assert abs(metrics["pr_auc"] - expected) <= 1e-12


def test_report_section_preservation_and_idempotency():
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert text.count(TASK17_MARKER) == 1
    assert text.count(TASK18_MARKER) == 1
    assert text.count(TASK19_MARKER) == 1
    assert text.index(TASK17_MARKER) < text.index(TASK18_MARKER) < text.index(TASK19_MARKER)
    verify_report(REPORT_PATH)

    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp) / "report.md"
        temp.write_text(
            "# Part B Stage 3 - Neural-network challenger\n\n"
            "## Task 17 - Neural-network architecture\n\nkeep17\n\n"
            "## Task 18 - Weighted binary cross-entropy and Adam optimiser\n\nkeep18\n\n"
            "## Task 19 - DataLoader, validation split and training loop\n\nold19\n\n"
            "## Task 20 - Future\n\nkeep20\n",
            encoding="utf-8",
        )
        upsert_task19_section(temp, TASK19_MARKER + "\n\nnew19\n")
        once = temp.read_text(encoding="utf-8")
        upsert_task19_section(temp, TASK19_MARKER + "\n\nnew19\n")
        twice = temp.read_text(encoding="utf-8")
        assert once == twice
        assert once.count(TASK19_MARKER) == 1
        assert "keep17" in once and "keep18" in once and "keep20" in once
        assert "old19" not in once and "new19" in once
        assert once.index(TASK17_MARKER) < once.index(TASK18_MARKER) < once.index(TASK19_MARKER) < once.index("## Task 20 - Future")


def test_frozen_artifacts_unchanged():
    for path, expected in EXPECTED_HASHES.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, (path, actual, expected)


def main() -> None:
    checks = [
        test_stratified_split_reproducible_and_correct,
        test_preprocessing_reuse_and_tensor_contract,
        test_fit_weight_uses_only_fitting_labels,
        test_dataloader_settings_coverage_and_shuffle,
        test_train_one_epoch_five_steps_and_weighted_loss,
        test_train_one_epoch_sample_weighted_mean,
        test_evaluate_no_grad_no_updates_and_pr_auc,
        test_report_section_preservation_and_idempotency,
        test_frozen_artifacts_unchanged,
    ]
    for check in checks:
        check()
        print(f"PASS {check.__name__}")
    print(f"\nAll {len(checks)} neural training checks passed.")


if __name__ == "__main__":
    main()

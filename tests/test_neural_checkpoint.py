"""
Focused checks for Part B Stage 3 Task 20: scheduler, early stopping, checkpoint.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe tests\\test_neural_checkpoint.py
"""

from __future__ import annotations

import copy
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from neural_challenger import (  # noqa: E402
    CancelMLP,
    EarlyStoppingPRAUC,
    build_adam_optimizer,
    build_cosine_scheduler,
    clone_model_state,
    evaluate,
    get_learning_rate,
    load_model_state_dict,
    predict_logits,
    restore_best_state,
    save_model_state_dict,
)
from partB_neural_checkpoint import (  # noqa: E402
    TASK17_MARKER,
    TASK18_MARKER,
    TASK19_MARKER,
    TASK20_MARKER,
    upsert_task20_section,
    verify_report,
)

CHECKPOINT_PATH = REPO_ROOT / "models" / "cancel_mlp.pt"
REPORT_PATH = REPO_ROOT / "reports" / "partB_neural_challenger.md"
MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
ETA_MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"

EXPECTED_HASHES = {
    MODEL_PATH: "ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab",
    THRESHOLD_PATH: "76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27",
    ETA_MODEL_PATH: "cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0",
}


def test_scheduler_configuration_and_actual_lr_changes():
    torch.manual_seed(0)
    model = CancelMLP(8)
    optimizer = build_adam_optimizer(model, lr=0.001, weight_decay=0.0)
    scheduler = build_cosine_scheduler(optimizer, t_max=60, eta_min=0.00001)

    assert get_learning_rate(optimizer) == 0.001
    assert scheduler.T_max == 60
    assert abs(float(scheduler.eta_min) - 0.00001) <= 1e-12

    lrs_used = []
    lrs_after = []
    for _ in range(5):
        lrs_used.append(get_learning_rate(optimizer))
        for p in model.parameters():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        optimizer.step()
        scheduler.step()
        lrs_after.append(get_learning_rate(optimizer))

    assert lrs_used[0] == 0.001
    assert lrs_after[0] < lrs_used[0]
    assert all(after < used for used, after in zip(lrs_used, lrs_after))
    assert len(set(round(v, 12) for v in lrs_after)) == 5


def test_scheduler_step_order_contract():
    torch.manual_seed(1)
    model = CancelMLP(4)
    opt = build_adam_optimizer(model, lr=0.001)
    sch = build_cosine_scheduler(opt, t_max=60, eta_min=0.00001)
    lr_before = get_learning_rate(opt)
    x = torch.randn(4, 4)
    y = torch.zeros((4, 1))
    loss = nn.BCEWithLogitsLoss()(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
    lr_mid = get_learning_rate(opt)
    assert abs(lr_mid - lr_before) <= 1e-15
    sch.step()
    lr_after = get_learning_rate(opt)
    assert lr_after < lr_before


def test_early_stopping_improvement_patience_and_ties():
    torch.manual_seed(0)
    model = CancelMLP(4)
    es = EarlyStoppingPRAUC(patience=8, min_delta=0.0, mode="max")

    r1 = es.step(0.2, 1, model)
    assert r1["improved"] is True and r1["epochs_without_improvement"] == 0 and r1["should_stop"] is False
    best_state_epoch1 = copy.deepcopy(es.best_state)

    r2 = es.step(0.2, 2, model)
    assert r2["improved"] is False and r2["epochs_without_improvement"] == 1 and r2["should_stop"] is False
    assert es.best_epoch == 1
    assert es.best_score == 0.2

    r3 = es.step(0.1, 3, model)
    assert r3["improved"] is False and r3["epochs_without_improvement"] == 2

    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    r4 = es.step(0.25, 4, model)
    assert r4["improved"] is True and r4["epochs_without_improvement"] == 0
    assert es.best_epoch == 4 and es.best_score == 0.25
    current = model.state_dict()
    for k in current:
        assert torch.equal(es.best_state[k].cpu(), current[k].cpu())
    assert any(not torch.equal(es.best_state[k].cpu(), best_state_epoch1[k].cpu()) for k in current)


def test_early_stopping_requires_eight_consecutive_non_improvements():
    model = CancelMLP(4)
    es = EarlyStoppingPRAUC(patience=8, min_delta=0.0, mode="max")
    seq = [0.5, 0.49, 0.49, 0.48, 0.47, 0.46, 0.45, 0.44, 0.43]
    results = []
    for i, s in enumerate(seq, start=1):
        results.append(es.step(s, i, model))
    assert [r["improved"] for r in results] == [True, False, False, False, False, False, False, False, False]
    assert [r["epochs_without_improvement"] for r in results] == [0, 1, 2, 3, 4, 5, 6, 7, 8]
    assert [r["should_stop"] for r in results] == [False, False, False, False, False, False, False, False, True]
    assert es.best_epoch == 1
    assert es.stop_epoch == 9


def test_early_stopping_max_epoch_cap_allows_no_trigger():
    model = CancelMLP(4)
    es = EarlyStoppingPRAUC(patience=8, min_delta=0.0, mode="max")
    scores = [0.1, 0.2, 0.15, 0.25, 0.24, 0.26, 0.25, 0.27, 0.26, 0.28]
    results = [es.step(s, i + 1, model) for i, s in enumerate(scores)]
    assert not any(r["should_stop"] for r in results)
    assert es.best_epoch == 10
    assert es.best_score == 0.28


def test_best_state_is_independent_deep_copy_with_buffers():
    torch.manual_seed(0)
    model = CancelMLP(6)
    es = EarlyStoppingPRAUC(patience=8)
    model.train()
    x = torch.randn(16, 6)
    _ = model(x)
    es.step(0.5, 1, model)
    best_snapshot = {k: v.clone() for k, v in es.best_state.items()}

    with torch.no_grad():
        for p in model.parameters():
            p.add_(5.0)
        model.bn1.running_mean.add_(3.0)
        model.bn1.running_var.add_(3.0)
        model.bn2.running_mean.add_(7.0)
        model.bn1.num_batches_tracked.add_(99)

    for k in best_snapshot:
        assert torch.equal(es.best_state[k].cpu(), best_snapshot[k].cpu())
    assert not torch.equal(es.best_state["fc1.weight"].cpu(), model.state_dict()["fc1.weight"].cpu())
    assert not torch.equal(es.best_state["bn1.running_mean"].cpu(), model.state_dict()["bn1.running_mean"].cpu())


def test_restore_best_state_not_last_epoch():
    torch.manual_seed(0)
    model = CancelMLP(5)
    es = EarlyStoppingPRAUC(patience=8)
    x = torch.randn(8, 5)
    y = torch.zeros((8, 1))
    opt = build_adam_optimizer(model)
    crit = nn.BCEWithLogitsLoss()

    loss = crit(model(x), y); opt.zero_grad(); loss.backward(); opt.step()
    es.step(0.9, 1, model)
    best_ref = copy.deepcopy(es.best_state)

    loss = crit(model(x), y); opt.zero_grad(); loss.backward(); opt.step()
    es.step(0.1, 2, model)
    last_state = copy.deepcopy(model.state_dict())
    assert not all(torch.equal(best_ref[k], last_state[k]) for k in best_ref)

    restore_best_state(model, es.best_state, strict=True)
    restored = model.state_dict()
    for k in best_ref:
        assert torch.equal(restored[k].cpu(), best_ref[k].cpu())


def test_checkpoint_save_load_roundtrip_and_official_checkpoint():
    torch.manual_seed(0)
    model = CancelMLP(8)
    model.eval()
    x = torch.randn(12, 8)
    with torch.no_grad():
        ref = model(x).cpu().numpy()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cancel_mlp.pt"
        save_model_state_dict(model, path)
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        assert isinstance(loaded, dict)
        assert "optimizer_state_dict" not in loaded
        assert "scheduler_state_dict" not in loaded

        fresh = CancelMLP(8)
        load_model_state_dict(fresh, path, device="cpu", strict=True)
        fresh.eval()
        with torch.no_grad():
            out = fresh(x).cpu().numpy()
        assert out.shape == ref.shape == (12, 1)
        assert np.max(np.abs(out - ref)) <= 1e-6

    assert CHECKPOINT_PATH.exists()
    state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    assert isinstance(state, dict)
    expected_keys = {
        "fc1.weight","fc1.bias","bn1.weight","bn1.bias","bn1.running_mean","bn1.running_var","bn1.num_batches_tracked",
        "fc2.weight","fc2.bias","bn2.weight","bn2.bias","bn2.running_mean","bn2.running_var","bn2.num_batches_tracked",
        "out.weight","out.bias"
    }
    assert set(state.keys()) == expected_keys
    official = CancelMLP(32)
    official.load_state_dict(state, strict=True)
    official.eval()
    nparams = sum(p.numel() for p in official.parameters())
    assert nparams == 4417
    with torch.no_grad():
        dummy = torch.zeros((4, 32), dtype=torch.float32)
        logits = official(dummy)
    assert logits.shape == (4, 1)
    assert torch.isfinite(logits).all()


def test_predict_logits_and_evaluate_return_logits():
    torch.manual_seed(0)
    model = CancelMLP(3)
    x = torch.randn(10, 3)
    y = torch.tensor([[0.],[1.],[0.],[0.],[1.],[0.],[0.],[1.],[0.],[0.]])
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    crit = nn.BCEWithLogitsLoss()
    metrics = evaluate(model, loader, crit, device="cpu")
    assert "logits" in metrics
    assert metrics["logits"].shape == (10, 1)
    assert metrics["probabilities"].shape == (10,)
    assert metrics["targets"].shape == (10,)
    probs_from_logits = 1 / (1 + np.exp(-metrics["logits"].reshape(-1)))
    assert np.max(np.abs(probs_from_logits - metrics["probabilities"])) <= 1e-6


def test_report_section_preservation_and_idempotency():
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert text.count(TASK17_MARKER) == 1
    assert text.count(TASK18_MARKER) == 1
    assert text.count(TASK19_MARKER) == 1
    assert text.count(TASK20_MARKER) == 1
    assert text.index(TASK17_MARKER) < text.index(TASK18_MARKER) < text.index(TASK19_MARKER) < text.index(TASK20_MARKER)
    verify_report(REPORT_PATH)

    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp) / "report.md"
        temp.write_text(
            "# Part B Stage 3 - Neural-network challenger\n\n"
            "## Task 17 - Neural-network architecture\n\nkeep17\n\n"
            "## Task 18 - Weighted binary cross-entropy and Adam optimiser\n\nkeep18\n\n"
            "## Task 19 - DataLoader, validation split and training loop\n\nkeep19\n\n"
            "## Task 20 - Learning-rate scheduler, early stopping and checkpoint\n\nold20\n\n"
            "## Task 21 - Future\n\nkeep21\n",
            encoding="utf-8",
        )
        upsert_task20_section(temp, TASK20_MARKER + "\n\nnew20\n")
        once = temp.read_text(encoding="utf-8")
        upsert_task20_section(temp, TASK20_MARKER + "\n\nnew20\n")
        twice = temp.read_text(encoding="utf-8")
        assert once == twice
        assert once.count(TASK20_MARKER) == 1
        assert "keep17" in once and "keep18" in once and "keep19" in once and "keep21" in once
        assert "old20" not in once and "new20" in once
        assert once.index(TASK17_MARKER) < once.index(TASK18_MARKER) < once.index(TASK19_MARKER) < once.index(TASK20_MARKER) < once.index("## Task 21 - Future")


def test_frozen_artifacts_unchanged():
    for path, expected in EXPECTED_HASHES.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, (path, actual, expected)


def main() -> None:
    checks = [
        test_scheduler_configuration_and_actual_lr_changes,
        test_scheduler_step_order_contract,
        test_early_stopping_improvement_patience_and_ties,
        test_early_stopping_requires_eight_consecutive_non_improvements,
        test_early_stopping_max_epoch_cap_allows_no_trigger,
        test_best_state_is_independent_deep_copy_with_buffers,
        test_restore_best_state_not_last_epoch,
        test_checkpoint_save_load_roundtrip_and_official_checkpoint,
        test_predict_logits_and_evaluate_return_logits,
        test_report_section_preservation_and_idempotency,
        test_frozen_artifacts_unchanged,
    ]
    for check in checks:
        check()
        print(f"PASS {check.__name__}")
    print(f"\nAll {len(checks)} neural checkpoint checks passed.")


if __name__ == "__main__":
    main()

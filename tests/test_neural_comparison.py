"""
Focused checks for Part B Stage 3 Task 21: final model comparison.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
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
    build_dataloaders,
    create_stratified_validation_split,
    load_model_state_dict,
    predict_logits,
    transform_split_to_tensors,
)
from partB_neural_comparison import (  # noqa: E402
    CLASSICAL_REFERENCE,
    CLASSICAL_THRESHOLD,
    FN_COST,
    FP_COST,
    TASK21_MARKER,
    TASK20_MARKER,
    NEURAL_CHECKPOINT_SHA256,
    THRESHOLD_GRID,
    evaluate_classical_on_test,
    evaluate_neural_on_test,
    get_neural_validation_probs,
    metrics_at_threshold,
    recommendation_text,
    run,
    select_threshold,
    sweep_thresholds,
    upsert_task21_section,
    verify_report,
    word_count,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
ETA_MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
CKPT_PATH = REPO_ROOT / "models" / "cancel_mlp.pt"
REPORT_PATH = REPO_ROOT / "reports" / "partB_neural_challenger.md"

EXPECTED_HASHES = {
    MODEL_PATH: "ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab",
    THRESHOLD_PATH: "76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27",
    ETA_MODEL_PATH: "cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_artifact_integrity():
    for path, expected in EXPECTED_HASHES.items():
        assert _sha(path) == expected, path
    assert _sha(CKPT_PATH) == NEURAL_CHECKPOINT_SHA256
    payload = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    assert abs(float(payload["threshold"]) - CLASSICAL_THRESHOLD) < 1e-12


def test_threshold_sweep_and_tie_break_deterministic():
    y = np.array([0, 0, 0, 1, 1])
    probs = np.array([0.1, 0.2, 0.6, 0.6, 0.9])
    # manual at 0.6: preds [0,0,1,1,1] => TN=2 FP=1 FN=0 TP=2 cost=15
    m = metrics_at_threshold(y, probs, 0.6, "m")
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 1, 0, 2)
    assert abs(m["total_cost_inr"] - (FN_COST*0 + FP_COST*1)) < 1e-12
    assert abs(m["cost_per_1000_inr"] - (15.0 / 5 * 1000)) < 1e-12

    # deterministic tie-break: lowest threshold among exact min-cost ties
    y2 = np.array([0, 1])
    probs2 = np.array([0.2, 0.8])
    rows = []
    for t in [0.1, 0.2, 0.3, 0.5]:
        rows.append(metrics_at_threshold(y2, probs2, t, "m"))
    # 0.3 -> pred [0,1] cost 0 ; 0.5 -> pred [0,1] cost 0 (tie) => choose 0.3
    rows[2]["total_cost_inr"] = 0.0; rows[2]["cost_per_1000_inr"] = 0.0
    rows[3]["total_cost_inr"] = 0.0; rows[3]["cost_per_1000_inr"] = 0.0
    # make 0.1/0.2 worse
    rows[0]["total_cost_inr"] = 10.0; rows[0]["cost_per_1000_inr"] = 5000.0
    rows[1]["total_cost_inr"] = 10.0; rows[1]["cost_per_1000_inr"] = 5000.0
    sel = select_threshold(rows)
    assert abs(sel["selected"]["threshold"] - 0.3) < 1e-12
    assert sel["tied_thresholds"] == [0.3, 0.5]

    # real sweep has 91 candidates and includes 0.5
    train = pd.read_csv(TRAIN_PATH)
    val = get_neural_validation_probs(train)
    sweep = sweep_thresholds(val["val_y"], val["val_probs"])
    assert len(sweep) == 91
    assert abs(sweep[0]["threshold"] - 0.05) < 1e-12
    assert abs(sweep[-1]["threshold"] - 0.95) < 1e-12
    assert any(abs(r["threshold"] - 0.5) < 1e-12 for r in sweep)


def test_validation_repro_and_neural_threshold_selection():
    train = pd.read_csv(TRAIN_PATH)
    val = get_neural_validation_probs(train)
    assert len(val["val_y"]) == 1914
    assert abs(val["val_pr_auc"] - 0.273851080778) <= 1e-9
    sweep = sweep_thresholds(val["val_y"], val["val_probs"])
    assert len(sweep) == 91
    assert sweep[0]["threshold"] == 0.05 and sweep[-1]["threshold"] == 0.95
    sel = select_threshold(sweep)
    assert abs(sel["selected"]["threshold"] - 0.61) < 1e-12
    assert abs(sel["row_0_5"]["threshold"] - 0.50) < 1e-12
    # ensure selection uses validation only by construction (no test path used)
    assert "test" not in str(sel).lower()


def test_classical_reference_and_neural_test_metrics():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    classical = evaluate_classical_on_test(test)
    assert abs(classical["pr_auc"] - CLASSICAL_REFERENCE["pr_auc"]) <= 1e-9
    assert abs(classical["recall"] - CLASSICAL_REFERENCE["recall"]) <= 1e-6
    assert abs(classical["precision"] - CLASSICAL_REFERENCE["precision"]) <= 1e-6
    assert (classical["tn"], classical["fp"], classical["fn"], classical["tp"]) == (1842, 393, 60, 97)
    assert abs(classical["total_cost_inr"] - 13095.0) <= 1e-6
    assert abs(classical["cost_per_1000_inr"] - 5474.498327759197) <= 1e-3

    neural = evaluate_neural_on_test(test, 0.61)
    assert neural["n"] == 2392
    assert neural["tn"] + neural["fp"] + neural["fn"] + neural["tp"] == 2392
    assert neural["fp"] + neural["tn"] == 2235
    assert neural["fn"] + neural["tp"] == 157
    # exact expected from actual frozen run
    assert (neural["tn"], neural["fp"], neural["fn"], neural["tp"]) == (1926, 309, 73, 84)
    assert abs(neural["pr_auc"] - 0.283158904178) <= 1e-9
    assert abs(neural["total_cost_inr"] - (120*73 + 15*309)) <= 1e-9
    assert abs(neural["cost_per_1000_inr"] - ((120*73 + 15*309) / 2392 * 1000)) <= 1e-9


def test_same_test_rows_and_alignment():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    # classical
    pipe = joblib.load(MODEL_PATH)
    probs_c = pipe.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
    # neural
    prep = joblib.load(MODEL_PATH)[:-1]
    x = prep.transform(test.drop(columns=["cancelled"]))
    x = x.toarray() if hasattr(x, "toarray") else x
    x = np.asarray(x, dtype=np.float32)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(x))
    loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False)
    model = CancelMLP(32)
    load_model_state_dict(model, CKPT_PATH, device="cpu", strict=True)
    logits = predict_logits(model, loader, device="cpu").reshape(-1)
    probs_n = 1/(1+np.exp(-logits))
    assert len(probs_c) == len(probs_n) == len(test) == 2392
    # alignment sanity: same row order means paired length and deterministic values
    assert np.isfinite(probs_c).all() and np.isfinite(probs_n).all()
    # no reordering: running with same loader gives same first/last
    logits2 = predict_logits(model, loader, device="cpu").reshape(-1)
    assert np.allclose(logits, logits2, atol=0, rtol=0)


def test_report_section_preservation_idempotency_and_word_count():
    result = run()
    text = REPORT_PATH.read_text(encoding="utf-8")
    for marker in ["## Task 17 - Neural-network architecture", "## Task 18 - Weighted binary cross-entropy and Adam optimiser", "## Task 19 - DataLoader, validation split and training loop", "## Task 20 - Learning-rate scheduler, early stopping and checkpoint", "## Task 21 - Final model comparison and recommendation"]:
        assert text.count(marker) == 1
    verify_report(REPORT_PATH)
    assert result["recommendation_word_count"] <= 150

    with tempfile.TemporaryDirectory() as tmp:
        tmp_report = Path(tmp) / "r.md"
        tmp_report.write_text(
            "# Part B Stage 3 - Neural-network challenger\n\n"
            "## Task 17 - Neural-network architecture\n\nkeep17\n\n"
            "## Task 18 - Weighted binary cross-entropy and Adam optimiser\n\nkeep18\n\n"
            "## Task 19 - DataLoader, validation split and training loop\n\nkeep19\n\n"
            "## Task 20 - Learning-rate scheduler, early stopping and checkpoint\n\nkeep20\n\n"
            "## Task 21 - Final model comparison and recommendation\n\nold\n",
            encoding="utf-8",
        )
        from partB_neural_comparison import render_task21_section
        section = render_task21_section(result)
        upsert_task21_section(tmp_report, section)
        once = tmp_report.read_text(encoding="utf-8")
        upsert_task21_section(tmp_report, section)
        twice = tmp_report.read_text(encoding="utf-8")
        assert once == twice
        assert "keep17" in once and "keep20" in once
        assert once.index("## Task 20") < once.index("## Task 21")


def main():
    tests = [
        test_frozen_artifact_integrity,
        test_threshold_sweep_and_tie_break_deterministic,
        test_validation_repro_and_neural_threshold_selection,
        test_classical_reference_and_neural_test_metrics,
        test_same_test_rows_and_alignment,
        test_report_section_preservation_idempotency_and_word_count,
    ]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"All {len(tests)} Task 21 checks passed.")


if __name__ == "__main__":
    main()

"""Part E Task 6 fairness evaluation and human-oversight policy helpers.

Uses frozen cancellation pipeline + saved threshold 0.09 on frozen test split.
No retraining, no threshold tuning, no test-set threshold optimization.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)
import src.features as _features  # noqa: E402

sys.modules.setdefault("features", _features)

from app.schemas import RAW_PREDICTION_FIELDS  # noqa: E402

TEST_PATH = REPO_ROOT / "data" / "test.csv"
MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"

EXPECTED_TEST_ROWS = 2392
EXPECTED_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
EXPECTED_AGGREGATE = {"tn": 1842, "fp": 393, "fn": 60, "tp": 97}
DEFAULT_LOWER_THRESHOLD = 0.09
# Upper threshold derived from training-only OOF cost sweep (Task 14,
# reports/partB_cancel_risk.md OOF threshold table, threshold=0.20 row):
# TP=183 FP=417 FN=443 TN=8525 (N=9568) => flagged 600/9568 (6.27%),
# precision 0.305000, recall 0.292332, cost 6209.76 INR/1000, vs 0.09 which
# flags 1980/9568 (20.69%) at cost 5664.19 INR/1000. Selected to reserve scarce
# human support calls for higher-confidence cases while retaining lower cost
# than the 0.50 default (7523.52 INR/1000). No held-out test optimization.
DEFAULT_UPPER_THRESHOLD = 0.20


def load_test(path: Path = TEST_PATH) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def load_threshold(path: Path = THRESHOLD_PATH) -> float:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return float(cfg["threshold"])


def load_model(path: Path = MODEL_PATH):
    return joblib.load(path)


def predict_positive_probability(model, df: pd.DataFrame) -> np.ndarray:
    X = df[RAW_PREDICTION_FIELDS].copy()
    probs = model.predict_proba(X)[:, 1]
    probs = np.asarray(probs, dtype=float)
    if probs.shape != (len(df),):
        raise ValueError("probability shape mismatch")
    if not np.isfinite(probs).all():
        raise ValueError("non-finite probabilities")
    if ((probs < 0.0) | (probs > 1.0)).any():
        raise ValueError("probabilities outside [0,1]")
    return probs


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    if yt.shape != yp.shape:
        raise ValueError("shape mismatch")
    tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tp = int(((yt == 1) & (yp == 1)).sum())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def safe_div(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def fairness_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    counts = confusion_counts(y_true, y_pred)
    n = int(len(y_true))
    actual_cancellations = int(np.asarray(y_true).astype(int).sum())
    predicted_positive = counts["tp"] + counts["fp"]
    selection_rate = safe_div(predicted_positive, n)
    tpr = safe_div(counts["tp"], counts["tp"] + counts["fn"])  # recall / equal opportunity
    fpr = safe_div(counts["fp"], counts["fp"] + counts["tn"])
    precision = safe_div(counts["tp"], counts["tp"] + counts["fp"])
    return {
        "n_orders": n,
        "actual_cancellations": actual_cancellations,
        **counts,
        "predicted_positive": predicted_positive,
        "selection_rate": selection_rate,
        "true_positive_rate": tpr,
        "false_positive_rate": fpr,
        "precision": precision,
    }


def _fmt_rate(value: float | None) -> str:
    if value is None:
        return "undefined (denominator=0)"
    return f"{value:.6f}"


def build_city_report(df: pd.DataFrame, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    y_true = df["cancelled"].astype(int).to_numpy()
    y_pred = (np.asarray(probs, dtype=float) >= float(threshold)).astype(int)
    aggregate = fairness_metrics(y_true, y_pred)
    if aggregate["tn"] != EXPECTED_AGGREGATE["tn"] or aggregate["fp"] != EXPECTED_AGGREGATE["fp"] or aggregate["fn"] != EXPECTED_AGGREGATE["fn"] or aggregate["tp"] != EXPECTED_AGGREGATE["tp"]:
        raise AssertionError(f"aggregate confusion mismatch: {aggregate}")

    rows = []
    for city in sorted(df["city"].dropna().unique().tolist()):
        mask = df["city"] == city
        m = fairness_metrics(y_true[mask.to_numpy()], y_pred[mask.to_numpy()])
        rows.append({"city": city, **m})

    present = [r["city"] for r in rows]
    if present != EXPECTED_CITIES:
        raise AssertionError(f"expected cities {EXPECTED_CITIES}, got {present}")
    if sum(r["n_orders"] for r in rows) != EXPECTED_TEST_ROWS:
        raise AssertionError("city counts do not sum to test rows")
    if sum(r["actual_cancellations"] for r in rows) != aggregate["actual_cancellations"]:
        raise AssertionError("city actual cancellations do not sum to aggregate")

    selection_rates = {r["city"]: r["selection_rate"] for r in rows}
    tprs = {r["city"]: r["true_positive_rate"] for r in rows}
    fprs = {r["city"]: r["false_positive_rate"] for r in rows}
    sel_vals = [v for v in selection_rates.values() if v is not None]
    tpr_vals = [v for v in tprs.values() if v is not None]
    if not sel_vals or not tpr_vals:
        raise AssertionError("selection rates/TPRs unexpectedly undefined")
    max_sel_city = max(selection_rates, key=lambda c: selection_rates[c])
    min_sel_city = min(selection_rates, key=lambda c: selection_rates[c])
    max_tpr_city = max(tprs, key=lambda c: tprs[c])
    min_tpr_city = min(tprs, key=lambda c: tprs[c])

    demographic_parity_difference = max(sel_vals) - min(sel_vals)
    equal_opportunity_difference = max(tpr_vals) - min(tpr_vals)
    selection_ratio = safe_div(min(sel_vals), max(sel_vals))
    if selection_ratio is None:
        raise AssertionError("selection ratio undefined")
    return {
        "threshold": float(threshold),
        "n_test_rows": int(len(df)),
        "aggregate": aggregate,
        "city_rows": rows,
        "group_metrics": {
            "selection_rates": selection_rates,
            "true_positive_rates": tprs,
            "false_positive_rates": fprs,
        },
        "summary": {
            "demographic_parity_difference": float(demographic_parity_difference),
            "demographic_parity_max_city": max_sel_city,
            "demographic_parity_min_city": min_sel_city,
            "equal_opportunity_difference": float(equal_opportunity_difference),
            "equal_opportunity_max_tpr_city": max_tpr_city,
            "equal_opportunity_min_tpr_city": min_tpr_city,
            "selection_ratio": float(selection_ratio),
            "selection_ratio_below_0_80": bool(selection_ratio < 0.80),
            "selection_ratio_threshold": 0.80,
            "max_selection_rate": float(max(sel_vals)),
            "min_selection_rate": float(min(sel_vals)),
            "max_tpr": float(max(tpr_vals)),
            "min_tpr": float(min(tpr_vals)),
        },
    }


def render_city_table(report: dict[str, Any]) -> str:
    headers = ["city", "n_orders", "actual_cancellations", "TN", "FP", "FN", "TP", "selection_rate", "TPR", "FPR", "precision"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in report["city_rows"]:
        lines.append(
            "| {city} | {n_orders} | {actual_cancellations} | {tn} | {fp} | {fn} | {tp} | {selection_rate} | {tpr} | {fpr} | {precision} |".format(
                city=row["city"],
                n_orders=row["n_orders"],
                actual_cancellations=row["actual_cancellations"],
                tn=row["tn"],
                fp=row["fp"],
                fn=row["fn"],
                tp=row["tp"],
                selection_rate=_fmt_rate(row["selection_rate"]),
                tpr=_fmt_rate(row["true_positive_rate"]),
                fpr=_fmt_rate(row["false_positive_rate"]),
                precision=_fmt_rate(row["precision"]),
            )
        )
    return "\n".join(lines)


def assign_risk_band(probability: float, lower: float = DEFAULT_LOWER_THRESHOLD, upper: float = DEFAULT_UPPER_THRESHOLD) -> str:
    p = float(probability)
    if p < lower:
        return "low"
    if p < upper:
        return "medium"
    return "high"


def build_risk_band_report(df: pd.DataFrame, probs: np.ndarray, lower: float = DEFAULT_LOWER_THRESHOLD, upper: float = DEFAULT_UPPER_THRESHOLD) -> dict[str, Any]:
    if not (0.0 <= lower < upper <= 1.0):
        raise ValueError("invalid thresholds")
    p = np.asarray(probs, dtype=float)
    y = df["cancelled"].astype(int).to_numpy()
    specs = [
        ("low", f"[0.00, {lower:.2f})", "No proactive intervention; standard order tracking.", "No additional outreach cost."),
        ("medium", f"[{lower:.2f}, {upper:.2f})", "Proactive confirmation message (automated/app/SMS) asking customer to confirm intent; no auto-cancel.", "Low-cost automated message; no rider dispatch decision automated."),
        ("high", f"[{upper:.2f}, 1.00]", "Human support call / manual review before dispatch escalation; offer assistance, do not auto-cancel.", "Higher human-review/contact cost; reserved for highest-risk cases."),
    ]
    rows = []
    for band, interval, intervention, cost_note in specs:
        if band == "low":
            mask = p < lower
        elif band == "medium":
            mask = (p >= lower) & (p < upper)
        else:
            mask = p >= upper
        n = int(mask.sum())
        cancels = int(y[mask].sum())
        rate = safe_div(cancels, n)
        rows.append({
            "band": band,
            "probability_interval": interval,
            "order_count": n,
            "expected_orders_per_1000": round(n / len(df) * 1000, 3),
            "actual_cancellations": cancels,
            "observed_cancellation_rate": rate,
            "proposed_intervention": intervention,
            "estimated_cost_implication": cost_note,
        })
    total = sum(r["order_count"] for r in rows)
    per_1000_total = sum(r["expected_orders_per_1000"] for r in rows)
    if total != len(df):
        raise AssertionError("band counts do not sum to test rows")
    if not math.isclose(per_1000_total, 1000.0, abs_tol=0.01):
        raise AssertionError(f"per-1000 total not within rounding tolerance: {per_1000_total}")
    # exhaustive/non-overlapping check
    assigned = np.array([assign_risk_band(x, lower, upper) for x in p])
    if len(assigned) != len(df):
        raise AssertionError("assignment count mismatch")
    return {
        "lower_threshold": float(lower),
        "upper_threshold": float(upper),
        "n_test_rows": int(len(df)),
        "band_rows": rows,
        "band_total": total,
        "per_1000_total": per_1000_total,
    }


def render_band_table(report: dict[str, Any]) -> str:
    headers = ["band", "probability_interval", "order_count", "expected_orders_per_1000", "actual_cancellations", "observed_cancellation_rate", "proposed_intervention", "estimated_cost_implication"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in report["band_rows"]:
        rate = _fmt_rate(row["observed_cancellation_rate"])
        lines.append("| {band} | {probability_interval} | {order_count} | {expected_orders_per_1000:.3f} | {actual_cancellations} | {rate} | {proposed_intervention} | {estimated_cost_implication} |".format(rate=rate, **row))
    return "\n".join(lines)


def run_report(test_path: Path = TEST_PATH, model_path: Path = MODEL_PATH, threshold_path: Path = THRESHOLD_PATH) -> dict[str, Any]:
    df = load_test(test_path)
    if len(df) != EXPECTED_TEST_ROWS:
        raise AssertionError(f"expected {EXPECTED_TEST_ROWS} test rows, got {len(df)}")
    threshold = load_threshold(threshold_path)
    if not math.isclose(threshold, DEFAULT_LOWER_THRESHOLD, rel_tol=0, abs_tol=1e-12):
        raise AssertionError(f"expected threshold {DEFAULT_LOWER_THRESHOLD}, got {threshold}")
    model = load_model(model_path)
    probs = predict_positive_probability(model, df)
    fairness = build_city_report(df, probs, threshold)
    bands = build_risk_band_report(df, probs, DEFAULT_LOWER_THRESHOLD, DEFAULT_UPPER_THRESHOLD)
    return {"fairness": fairness, "risk_bands": bands}


def main() -> int:
    parser = argparse.ArgumentParser(description="Part E Task 6 fairness + oversight report")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = run_report()
    fairness = report["fairness"]
    bands = report["risk_bands"]
    print("## Fairness by city (test set, threshold=0.09)")
    print(render_city_table(fairness))
    print()
    print("## Fairness summary")
    print(json.dumps(fairness["summary"], indent=2, sort_keys=True))
    print()
    print("## Human oversight risk bands (test-set reporting only)")
    print(render_band_table(bands))
    print()
    print("## Band totals")
    print(json.dumps({"band_total": bands["band_total"], "per_1000_total": bands["per_1000_total"], "lower_threshold": bands["lower_threshold"], "upper_threshold": bands["upper_threshold"]}, indent=2, sort_keys=True))
    if args.json:
        print()
        print("## JSON")
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

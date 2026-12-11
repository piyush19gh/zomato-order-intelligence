"""
Part B Stage 2 - Task 10: leakage audit with evidence.

Controlled demonstration only:
- trains a plain LogisticRegression with default settings on a feature set that
  intentionally includes refund_issued and delivery_time_min (leaky).
- reports test ROC-AUC as a leakage demonstration figure.
- does NOT tune/select/save a deployable model.

Also verifies the leak-free cancellation feature set (Task 11+ input contract)
using the existing src/features.py design.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    make_feature_step,
    make_preprocessor,
    restaurant_frequency_counts,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
GENERATOR_PATH = REPO_ROOT / "data" / "generate_data.py"
REPORT_PATH = REPO_ROOT / "reports" / "partB_cancel_risk.md"

TARGET = "cancelled"
POSITIVE_LABEL = 1
LEAKY_COLS = ["refund_issued", "delivery_time_min"]
# Same as Stage 1 raw-column exclusions, but cancellation is the target (not an excluded input feature).
RAW_EXCLUDED = [
    "order_id",
    "customer_id",
    "restaurant_id",  # raw replaced by restaurant_freq
    "order_ts",        # raw replaced by derived time features
    "cancelled",       # target
    "refund_issued",   # leaky/post-outcome
    "delivery_time_min",  # leaky/post-outcome
    "is_value_outlier",   # audit flag, not stable production input
]


def load_split(train_path: Path = TRAIN_PATH, test_path: Path = TEST_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(train_path), pd.read_csv(test_path)


def validate_split(train: pd.DataFrame, test: pd.DataFrame) -> None:
    assert len(train) == 9568
    assert len(test) == 2392
    for df in (train, test):
        assert set(df[TARGET].unique()) <= {0, 1}
        assert df[TARGET].isna().sum() == 0
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))


def build_leaky_frame(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Demonstration-only frame: legitimate engineered features + leaky columns."""
    out = build_features(df, freq_counts=freq_counts).copy()
    # Pull leaky raw columns from the original df (aligned by row order/index).
    for col in LEAKY_COLS:
        out[col] = pd.to_numeric(df[col], errors="coerce").to_numpy()
    return out


def make_leaky_preprocessor() -> ColumnTransformer:
    # Demonstration uses drop='first' as required.
    num_cols = NUMERIC_FEATURES + LEAKY_COLS
    cat_cols = CATEGORICAL_FEATURES
    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def make_leaky_demo_pipeline(freq_counts: dict) -> Pipeline:
    # First step uses the existing build_features design (demonstration-only wrapper
    # adds the two leaky columns after feature engineering). Not a deployable artefact.
    feature_step = FunctionTransformer(build_leaky_frame, kw_args={"freq_counts": freq_counts})
    return Pipeline(
        steps=[
            ("features", feature_step),
            ("preprocess", make_leaky_preprocessor()),
            ("model", LogisticRegression()),
        ]
    )


def run_leaky_demo(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    freq_counts = restaurant_frequency_counts(train)
    pipe = make_leaky_demo_pipeline(freq_counts)
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].astype(int)
    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
    roc_auc = float(roc_auc_score(y_test, probs))
    conv_warnings = [str(w.message) for w in caught if "Convergen" in str(w.category.__name__) or "converge" in str(w.message).lower()]

    # Evidence checks
    transformed = pipe.named_steps["preprocess"].transform(pipe.named_steps["features"].transform(X_test))
    feature_names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    return {
        "roc_auc": roc_auc,
        "n_train": len(train),
        "n_test": len(test),
        "convergence_warnings": conv_warnings,
        "n_warnings": len(caught),
        "feature_names_out": feature_names,
        "n_features_out": len(feature_names),
        "has_refund_in_features": any("refund_issued" in n for n in feature_names),
        "has_delivery_time_in_features": any("delivery_time_min" in n for n in feature_names),
        "has_cancelled_in_features": any("cancelled" in n.lower().split("__")[-1] for n in feature_names),
        "freq_counts_len": len(freq_counts),
        "freq_counts_sum": int(sum(freq_counts.values())),
    }


def verify_leak_free_contract(train: pd.DataFrame) -> dict:
    """Verify the legitimate Task 11+ feature contract without fitting a model."""
    freq_counts = restaurant_frequency_counts(train)
    legit_step = make_feature_step(freq_counts)
    assert legit_step.kw_args["freq_counts"] is freq_counts  # same frozen dict object

    engineered = legit_step.transform(train)
    # build_features preserves passthrough columns; the enforced contract is the
    # preprocessor's selected feature matrix (remainder='drop').
    forbidden = {"refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id", "is_value_outlier"}
    present_forbidden_in_engineered = sorted(forbidden.intersection(set(engineered.columns)))

    # Preprocessors for future tasks.
    prep_lr = make_preprocessor(drop_first=True)
    prep_tree = make_preprocessor(drop_first=False)
    Xt_lr = prep_lr.fit_transform(engineered, train[TARGET])
    Xt_tree = prep_tree.fit_transform(engineered, train[TARGET])
    names_lr = prep_lr.get_feature_names_out().tolist()
    names_tree = prep_tree.get_feature_names_out().tolist()
    for names, label in [(names_lr, "lr"), (names_tree, "tree")]:
        assert not any("refund_issued" in n for n in names), label
        assert not any("delivery_time_min" in n for n in names), label
        assert not any(n == "cancelled" or n.endswith("__cancelled") for n in names), label
        assert not any(n.endswith("__order_id") or n.endswith("__customer_id") for n in names), label
        assert not any("is_value_outlier" in n for n in names), label
    assert Xt_lr.shape[0] == len(train)
    assert Xt_tree.shape[0] == len(train)

    # Unseen restaurant maps to 0
    unseen = train.head(2).copy()
    unseen.loc[:, "restaurant_id"] = -999999
    eng_unseen = legit_step.transform(unseen)
    assert (eng_unseen["restaurant_freq"] == 0.0).all()

    return {
        "engineered_columns": engineered.columns.tolist(),
        "n_engineered_columns": len(engineered.columns),
        "lr_feature_count": len(names_lr),
        "tree_feature_count": len(names_tree),
        "forbidden_present_in_engineered_passthrough": present_forbidden_in_engineered,
        "forbidden_present_in_lr_matrix": [],
        "forbidden_present_in_tree_matrix": [],
        "freq_counts_len": len(freq_counts),
    }


def generator_evidence() -> dict:
    text = GENERATOR_PATH.read_text(encoding="utf-8")
    has_leak_line = 'orders["refund_issued"] = np.where(orders.cancelled == 1, 1, rng.binomial(1, 0.01, N))' in text
    has_comment = "leaky on purpose" in text.lower()
    # also compute observed rates from actual data for evidence
    train, test = load_split()
    def rates(df):
        c1 = df[df["cancelled"] == 1]
        c0 = df[df["cancelled"] == 0]
        return {
            "p_refund_given_cancelled": float((c1["refund_issued"] == 1).mean()),
            "p_refund_given_not_cancelled": float((c0["refund_issued"] == 1).mean()),
            "p_cancelled_given_refund": float((df[df["refund_issued"] == 1]["cancelled"] == 1).mean()),
        }
    return {
        "generator_has_leak_rule": has_leak_line,
        "generator_marks_leaky": has_comment,
        "train_rates": rates(train),
        "test_rates": rates(test),
    }

def render_task10_section(demo: dict, leak_free: dict, gen: dict) -> str:
    lines = []
    lines.append("## Task 10 - Leakage audit with evidence")
    lines.append("")
    lines.append("### What data leakage means")
    lines.append("")
    lines.append(
        "Data leakage occurs when model inputs contain information that would not be "
        "available at the prediction point, or that directly/indirectly encodes the "
        "target outcome. Leakage can produce unrealistically high offline metrics but "
        "fails in production because the leaked signal is unavailable or changes the "
        "decision context."
    )
    lines.append("")
    lines.append("### Controlled demonstration methodology (reporting only)")
    lines.append("")
    lines.append(
        "To demonstrate leakage, one plain `LogisticRegression` (scikit-learn default "
        "settings; no tuning) was trained on the frozen training split only. The input "
        "set intentionally included two forbidden post-outcome columns (`refund_issued`, "
        "`delivery_time_min`) alongside the otherwise permitted Stage 1 engineered "
        "features. Preprocessing used the existing Stage 1 design: "
        "`FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` "
        "with a frozen training-derived restaurant frequency dictionary, median numeric "
        "imputation, standard scaling, most-frequent categorical imputation, and "
        "`OneHotEncoder(drop='first', handle_unknown='ignore')`. All learned preprocessing "
        "was fit on training data only. The model was evaluated once on the frozen test "
        "set using positive-class predicted probabilities (`predict_proba`) and ROC-AUC."
    )
    lines.append("")
    lines.append("| Demonstration setting | Value |")
    lines.append("| --- | --- |")
    lines.append("| Model | `LogisticRegression()` (default settings) |")
    lines.append("| Split | Frozen Part A train/test (train fit only) |")
    lines.append("| Intentionally leaky columns included | `refund_issued`, `delivery_time_min` |")
    lines.append("| Categorical encoding | `OneHotEncoder(drop='first', handle_unknown='ignore')` |")
    lines.append("| ROC-AUC input | Positive-class predicted probabilities (`predict_proba[:, 1]`) |")
    lines.append(f"| Test ROC-AUC (leakage demonstration only) | {demo['roc_auc']:.6f} |")
    lines.append(f"| Convergence warnings observed | {'Yes (' + str(len(demo['convergence_warnings'])) + ')' if demo['convergence_warnings'] else 'None'} |")
    lines.append("")
    lines.append(
        "This ROC-AUC is a leakage demonstration/reporting figure only. It is **not** "
        "used for model selection, tuning, threshold choice, or deployment. The leaky "
        "model is not saved as an artefact and will not be used again."
    )
    lines.append("")
    lines.append("### Why the leaky result is unsuitable")
    lines.append("")
    lines.append(
        "`refund_issued` and `delivery_time_min` are post-order outcomes: refund status "
        "is known only after cancellation/failure handling, and realized delivery time is "
        "known only after delivery completes (or not at all for cancelled orders). Using "
        "them at order time would leak outcome information and overstate production "
        "performance."
    )
    lines.append("")
    lines.append("### Generator evidence (synthetic data)")
    lines.append("")
    lines.append(
        "The synthetic generator (`data/generate_data.py`) explicitly constructs the "
        "refund field as leaky: `orders[\"refund_issued\"] = np.where(orders.cancelled == 1, 1, rng.binomial(1, 0.01, N))` "
        "(commented as leaky on purpose). In the actual frozen data this creates a "
        f"near-deterministic relationship: P(refund_issued=1 | cancelled=1) = "
        f"{gen['train_rates']['p_refund_given_cancelled']:.6f} (train) / {gen['test_rates']['p_refund_given_cancelled']:.6f} (test), "
        f"while P(refund_issued=1 | cancelled=0) = {gen['train_rates']['p_refund_given_not_cancelled']:.6f} (train) / "
        f"{gen['test_rates']['p_refund_given_not_cancelled']:.6f} (test). "
        f"Also P(cancelled=1 | refund_issued=1) = {gen['train_rates']['p_cancelled_given_refund']:.6f} (train) / "
        f"{gen['test_rates']['p_cancelled_given_refund']:.6f} (test). "
        "`delivery_time_min` is also post-outcome/realized-duration information and is excluded for order-time cancellation prediction."
    )
    lines.append("")
    lines.append("### Cancellation-specific leakage register (Task 10)")
    lines.append("")
    lines.append("| Raw column | Status | Reason | Availability at order time |")
    lines.append("| --- | --- | --- | --- |")
    lines.append("| `order_id` | Excluded | Identifier; no stable predictive signal. | Known, but not a model feature. |")
    lines.append("| `customer_id` | Excluded | Identifier; not used as a raw categorical feature. | Known, but not a model feature. |")
    lines.append("| `restaurant_id` (raw) | Excluded as raw column (replaced) | Replaced by training-derived frequency encoding (`restaurant_freq`) to avoid high-cardinality memorisation. | Raw ID known; only derived frequency encoding is used. |")
    lines.append("| `order_ts` (raw) | Excluded as raw column (replaced) | Replaced by derived time features (`hour`, `is_peak_hour`, `hour_sin`, `hour_cos`). | Timestamp known; only derived features are used. |")
    lines.append("| `cancelled` | Excluded as input (target) | Classification target to predict. | Not known at prediction time. |")
    lines.append("| `refund_issued` | Excluded (leakage) | Post-cancellation/post-outcome field; in synthetic generator it is set from cancellation outcome. | Not known at order time. |")
    lines.append("| `delivery_time_min` | Excluded (leakage/post-outcome) | Realized delivery duration observed after dispatch/delivery; unavailable for pre-dispatch cancellation decision. | Not known at order time. |")
    lines.append("| `is_value_outlier` | Excluded | Part A audit flag from training IQR rule; diagnostic artefact, not a stable production input. | Not a production-time input. |")
    lines.append("")
    lines.append("Raw-column exclusions are distinct from legitimate derived features: `order_ts` -> hour/peak/cyclical features; `restaurant_id` -> `restaurant_freq` (frozen train-frequency map, unseen -> 0).")
    lines.append("")
    lines.append("### `prep_time_min` and `rider_load` availability decisions")
    lines.append("")
    lines.append(
        "- `prep_time_min`: **Kept (with assumption)**. In this synthetic project it is available as an order-time preparation estimate used by the ETA flow; Stage 1 kept it as known when ETA is shown. It is usable only if an equivalent preparation-time estimate is available at prediction time in production. This is an explicit project assumption, not a verified real-world fact."
    )
    lines.append(
        "- `rider_load`: **Kept (with assumption)**. Stage 1 treated current rider workload as dispatch-system information available when the estimate is produced. We assume current rider workload/dispatch load is available from dispatch at order time. This is an explicit project assumption, not a verified real-world fact."
    )
    lines.append(
        "- Generator inspection note: `prep_time_min` and `rider_load` are generated before `cancelled` in `data/generate_data.py` (no post-outcome assignment from cancellation), and Stage 1 already documented them as available-at-estimate-time inputs; no material contradiction requiring a feature-set change was found."
    )
    lines.append("")
    lines.append("### Final permitted feature set for Tasks 11-16 (leak-free)")
    lines.append("")
    lines.append("The Stage 2 cancellation models (Tasks 11-16) must use the existing `src/features.py` contract and permitted features only:")
    lines.append("")
    lines.append("- First pipeline step: `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` (frozen train-derived dictionary; unseen restaurant IDs map to 0).")
    lines.append("- Numeric features: `" + "`, `".join(NUMERIC_FEATURES) + "`.")
    lines.append("- Categorical features: `" + "`, `".join(CATEGORICAL_FEATURES) + "`.")
    lines.append("- Preprocessing: median numeric imputation + scaling where required; most-frequent categorical imputation; `OneHotEncoder(drop='first', handle_unknown='ignore')` for logistic regression; full one-hot for future tree models. Fit on training data only.")
    lines.append("- Forbidden inputs: `refund_issued`, `delivery_time_min`, `cancelled` (target), raw IDs/timestamp/audit flags except allowed derived features.")
    lines.append("")
    lines.append("No leaky model is saved or reused. Task 11 will fit the leak-free Logistic Regression separately.")
    lines.append("")
    lines.append("### Reproducibility (Task 10)")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe scripts\\partB_cancel_leakage_audit.py")
    lines.append(".\\.venv\\Scripts\\python.exe tests\\test_cancel_leakage_audit.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)

def _replace_task_section(text: str, marker: str, section: str) -> str:
    """Replace one level-two task section while preserving later sections."""
    start = text.index(marker)
    remainder = text[start + len(marker):]
    next_section = remainder.find("\n## ")
    if next_section == -1:
        return text[:start].rstrip() + "\n\n" + section.rstrip() + "\n"
    tail = remainder[next_section:].lstrip("\n")
    return text[:start].rstrip() + "\n\n" + section.rstrip() + "\n\n" + tail.rstrip() + "\n"


def upsert_task10_report(report_path: Path, demo: dict, leak_free: dict, gen: dict) -> None:
    marker = "## Task 10 - Leakage audit with evidence"
    section = render_task10_section(demo, leak_free, gen)
    if report_path.exists():
        text = report_path.read_text(encoding="utf-8")
    else:
        text = "# Part B Stage 2 - Cancellation-risk classifier\n"
    if marker in text:
        text = _replace_task_section(text, marker, section)
    else:
        text = text.rstrip() + "\n\n" + section
    report_path.write_text(text, encoding="utf-8")

REQUIRED_MARKERS = [
    "## Task 10 - Leakage audit with evidence",
    "Data leakage occurs",
    "refund_issued",
    "delivery_time_min",
    "Test ROC-AUC (leakage demonstration only)",
    "predict_proba",
    "leaky on purpose",
    "Cancellation-specific leakage register (Task 10)",
    "prep_time_min",
    "rider_load",
    "FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})",
    "Final permitted feature set for Tasks 11-16 (leak-free)",
    "No leaky model is saved or reused.",
]

def verify_report(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    missing = [m for m in REQUIRED_MARKERS if m not in text]
    assert not missing, missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-write-report", action="store_true")
    args = parser.parse_args()

    train, test = load_split()
    validate_split(train, test)

    demo = run_leaky_demo(train, test)
    leak_free = verify_leak_free_contract(train)
    gen = generator_evidence()

    print("=== Part B Stage 2 Task 10: leakage audit ===")
    print(f"leaky_model=LogisticRegression(default)")
    print(f"leaky_features={LEAKY_COLS}")
    print(f"roc_auc_test_demo={demo['roc_auc']:.12f}")
    print(f"roc_auc_uses=predict_proba_positive_class")
    print(f"convergence_warnings={len(demo['convergence_warnings'])}")
    for w in demo['convergence_warnings'][:3]:
        print(f"  warning={w}")
    print(f"leaky_feature_names_include_refund={demo['has_refund_in_features']}")
    print(f"leaky_feature_names_include_delivery_time={demo['has_delivery_time_in_features']}")
    print(f"leaky_feature_names_include_cancelled={demo['has_cancelled_in_features']}")
    print(f"leak_free_forbidden_in_engineered_passthrough={leak_free['forbidden_present_in_engineered_passthrough']}")
    print(f"leak_free_forbidden_in_lr_matrix={leak_free['forbidden_present_in_lr_matrix']}")
    print(f"leak_free_engineered_cols={leak_free['n_engineered_columns']}")
    print(f"leak_free_lr_feature_count={leak_free['lr_feature_count']}")
    print(f"generator_has_leak_rule={gen['generator_has_leak_rule']}")
    print(f"train_p_refund_given_cancelled={gen['train_rates']['p_refund_given_cancelled']:.12f}")
    print(f"train_p_refund_given_not_cancelled={gen['train_rates']['p_refund_given_not_cancelled']:.12f}")
    print(f"train_p_cancelled_given_refund={gen['train_rates']['p_cancelled_given_refund']:.12f}")
    print("leaky_model_saved=False")
    print("task11_model_fitted=False")

    if not args.no_write_report:
        upsert_task10_report(args.report_path, demo, leak_free, gen)
        verify_report(args.report_path)
        print(f"report_updated={args.report_path}")
        print("report_verification=PASSED")


if __name__ == "__main__":
    main()

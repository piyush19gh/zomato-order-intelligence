from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.partC_anomaly_detection import (  # noqa: E402
    DEPLOYMENT_RECOMMENDATION,
    ISOF_FEATURES,
    ISOF_PARAMS,
    REPORT_PATH,
    TASK3_HEADING,
    TASK4_HEADING,
    TRAIN_PATH,
    TEST_PATH,
    TRUTH_PATH,
    count_words,
    evaluate_flags,
    iqr_flags,
    isolation_forest_flags,
    isolation_forest_flags_with_params,
    load_combined_cleaned_orders,
    median_impute_for_anomaly,
    prepare_task3_data,
    render_task3_report,
    render_task4_report,
    run_task3,
    run_task4_sensitivity,
    sklearn_metric_check,
    upsert_task3_section,
    upsert_task4_section,
    validate_combined_orders,
    verify_report_task3,
    verify_report_task4,
    zscore_flags,
)


def assert_close(name, actual, expected, tol=1e-9):
    if abs(actual - expected) > tol:
        raise AssertionError(f"{name}: expected {expected}, got {actual}")


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    truth = pd.read_csv(TRUTH_PATH)
    combined = load_combined_cleaned_orders()
    checks = validate_combined_orders(combined, truth)
    assert len(train) == 9568
    assert len(test) == 2392
    assert checks["combined_rows"] == 11960
    assert checks["unique_order_ids"] == 11960
    assert checks["duplicate_order_ids"] == 0
    assert checks["truth_rows"] == 120
    assert checks["truth_unique_ids"] == 120
    assert checks["all_truth_ids_present"] is True
    # no overlap
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))
    # all truth ids present
    assert set(truth["order_id"].astype(str)).issubset(set(combined["order_id"].astype(str)))

    # median imputation on combined
    impute_cols = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr"]
    imputed, medians = median_impute_for_anomaly(combined, impute_cols)
    for c in impute_cols:
        assert_close(f"median {c}", medians[c], float(combined[c].median(skipna=True)), 1e-12)
        assert int(imputed[c].isna().sum()) == 0
        # only missing filled
        orig_missing = combined[c].isna()
        if orig_missing.any():
            assert (imputed.loc[orig_missing, c] == medians[c]).all()
        # non-missing unchanged
        if (~orig_missing).any():
            assert np.allclose(imputed.loc[~orig_missing, c].astype(float), combined.loc[~orig_missing, c].astype(float), equal_nan=False)
    # alignment preserved
    assert imputed["order_id"].astype(str).equals(combined["order_id"].astype(str))

    # Z-score synthetic fixture
    zdf = pd.DataFrame({"order_id":["a","b","c","d"], "order_value_inr":[10.0,10.0,10.0,100.0]})
    zflags, zdet = zscore_flags(zdf, "order_value_inr")
    mean = 32.5
    std_pop = np.std([10,10,10,100], ddof=0)
    assert_close("z mean", zdet["mean"], mean, 1e-12)
    assert_close("z std", zdet["std_population"], std_pop, 1e-12)
    # z for 100 is (100-32.5)/std = 1.732 < 3 so not flagged; abs>3 none
    assert zflags.tolist() == [False, False, False, False]
    zdf2 = pd.DataFrame({"order_id":list("abcdefghijk"), "order_value_inr":[10,10,10,10,10,10,10,10,10,10,1000]})
    zflags2, zdet2 = zscore_flags(zdf2, "order_value_inr")
    # compute manually
    vals=np.array([10,10,10,10,10,10,10,10,10,10,1000],dtype=float)
    zs=(vals-vals.mean())/vals.std(ddof=0)
    expected=(np.abs(zs)>3)
    assert zflags2.tolist() == expected.tolist()
    assert zflags2.tolist()[-1] == True
    assert sum(zflags2.tolist()) == 1

    # IQR synthetic fixture (strictly outside fences)
    idf = pd.DataFrame({"order_id":list("abcdef"), "order_value_inr":[10,20,30,40,50,1000]})
    iflags, idet = iqr_flags(idf, "order_value_inr")
    q1 = 22.5; q3=47.5; iqr=25.0; lower=q1-1.5*iqr; upper=q3+1.5*iqr
    assert_close("iqr q1", idet["q1"], q1, 1e-12)
    assert_close("iqr q3", idet["q3"], q3, 1e-12)
    assert_close("iqr iqr", idet["iqr"], iqr, 1e-12)
    assert_close("iqr lower", idet["lower_fence"], lower, 1e-12)
    assert_close("iqr upper", idet["upper_fence"], upper, 1e-12)
    # 1000 > 85 => flagged; others inside
    assert iflags.tolist() == [False, False, False, False, False, True]
    # boundary case: exactly on fence should NOT be flagged (strictly outside only)
    bdf = pd.DataFrame({"order_value_inr":[1,1,1,1,1,10], "order_id":list("uvwxyz")})
    bflags, bdet = iqr_flags(bdf, "order_value_inr")
    assert_close("iqr boundary q1", bdet["q1"], 1.0, 1e-12)
    assert_close("iqr boundary q3", bdet["q3"], 1.0, 1e-12)
    assert_close("iqr boundary lower", bdet["lower_fence"], 1.0, 1e-12)
    assert_close("iqr boundary upper", bdet["upper_fence"], 1.0, 1e-12)
    assert bflags.tolist() == [False, False, False, False, False, True]

    # Isolation Forest config/feature contract
    iso_flag, iso_details, iso_model = isolation_forest_flags(imputed, ISOF_FEATURES)
    assert iso_details["features"] == ISOF_FEATURES
    assert iso_details["params"] == ISOF_PARAMS
    assert isinstance(iso_model, IsolationForest)
    assert iso_model.n_estimators == 100
    assert iso_model.contamination == 0.01
    assert iso_model.random_state == 42
    assert len(iso_flag) == 11960
    assert iso_flag.dtype == bool

    # Real run
    payload = run_task3()
    assert len(payload["z_flag"]) == 11960
    assert len(payload["iqr_flag"]) == 11960
    assert len(payload["iso_flag"]) == 11960
    assert payload["combined_imputed"]["order_id"].astype(str).equals(payload["combined"]["order_id"].astype(str))
    truth_ids = set(truth["order_id"].astype(str))

    # Manual metric verification against sklearn for real methods
    for m in payload["methods"]:
        flags = {"Z-score (order_value_inr)": payload["z_flag"], "IQR (order_value_inr)": payload["iqr_flag"], "Isolation Forest (5 features)": payload["iso_flag"]}[m["method"]]
        sk = sklearn_metric_check(payload["combined_imputed"], flags, truth_ids)
        assert_close(f"{m['method']} precision", m["precision"], sk["precision"], 1e-12)
        assert_close(f"{m['method']} recall", m["recall"], sk["recall"], 1e-12)
        assert_close(f"{m['method']} f1", m["f1"], sk["f1"], 1e-12)
        # manual counts
        pred_ids = set(payload["combined_imputed"].loc[flags.astype(bool), "order_id"].astype(str))
        tp=len(pred_ids & truth_ids); fp=len(pred_ids-truth_ids); fn=len(truth_ids-pred_ids)
        assert m["true_positives"]==tp and m["false_positives"]==fp and m["false_negatives"]==fn
        assert m["flagged_count"]==tp+fp
        prec = tp/(tp+fp) if (tp+fp) else 0.0
        rec = tp/(tp+fn) if (tp+fn) else 0.0
        f1 = (2*prec*rec/(prec+rec)) if (prec+rec) else 0.0
        assert_close(f"{m['method']} manual precision", m["precision"], prec, 1e-12)
        assert_close(f"{m['method']} manual recall", m["recall"], rec, 1e-12)
        assert_close(f"{m['method']} manual f1", m["f1"], f1, 1e-12)

    # expected actual results from deterministic config
    by = {m["method"]: m for m in payload["methods"]}
    z = by["Z-score (order_value_inr)"]
    assert (z["flagged_count"], z["true_positives"], z["false_positives"], z["false_negatives"]) == (120,120,0,0)
    iqr = by["IQR (order_value_inr)"]
    assert (iqr["flagged_count"], iqr["true_positives"], iqr["false_positives"], iqr["false_negatives"]) == (156,120,36,0)
    iso = by["Isolation Forest (5 features)"]
    assert (iso["flagged_count"], iso["true_positives"], iso["false_positives"], iso["false_negatives"]) == (120,117,3,3)
    assert all(m["matches_sklearn"] for m in payload["methods"])

    # report preservation / idempotency
    report = REPORT_PATH
    before = report.read_text(encoding="utf-8")
    assert before.count("## Task 1 - Customer segmentation") == 1
    assert before.count("## Task 2 - Segment profiling and dimensionality reduction") == 1
    assert before.count(TASK3_HEADING) == 1
    verify_report_task3(report, payload)
    section = render_task3_report(payload)
    upsert_task3_section(report, section)
    after = report.read_text(encoding="utf-8")
    assert after == before
    verify_report_task3(report, payload)

    # fake upsert keeps task4
    fake = before + "\n## Task 4 - Placeholder\n\nKeep me.\n"
    tmp = ROOT / "reports" / "_tmp_task3.md"
    tmp.write_text(fake, encoding="utf-8")
    try:
        upsert_task3_section(tmp, section)
        updated = tmp.read_text(encoding="utf-8")
        assert updated.count(TASK3_HEADING) == 1
        assert "## Task 4 - Placeholder" in updated
        assert "Keep me." in updated
        assert updated.index(TASK3_HEADING) < updated.index("## Task 4 - Placeholder")
    finally:
        tmp.unlink(missing_ok=True)

    # Task 4 sensitivity
    prepared = prepare_task3_data()
    sens = run_task4_sensitivity(prepared)
    rows = sens["rows"]
    assert [r["contamination"] for r in rows] == [0.005, 0.01, 0.02]
    for r in rows:
        flags = sens["flags_by_contamination"][r["contamination"]]
        assert len(flags) == 11960
        assert flags.astype(bool).sum() == r["flagged_count"]
        sk = sklearn_metric_check(prepared["combined_imputed"], flags, set(truth["order_id"].astype(str)))
        assert_close(f"sens {r['contamination']} precision", r["precision"], sk["precision"], 1e-12)
        assert_close(f"sens {r['contamination']} recall", r["recall"], sk["recall"], 1e-12)
        assert_close(f"sens {r['contamination']} f1", r["f1"], sk["f1"], 1e-12)
        assert r["matches_sklearn"] is True
        assert r["details"]["params"]["n_estimators"] == 100
        assert r["details"]["params"]["random_state"] == 42
        assert r["details"]["features"] == ISOF_FEATURES
    byc = {r["contamination"]: r for r in rows}
    c005 = byc[0.005]; c01 = byc[0.01]; c02 = byc[0.02]
    # actual results (deterministic)
    assert (c005["flagged_count"], c005["true_positives"], c005["false_positives"], c005["false_negatives"]) == (60,60,0,60)
    assert (c01["flagged_count"], c01["true_positives"], c01["false_positives"], c01["false_negatives"]) == (120,117,3,3)
    assert (c02["flagged_count"], c02["true_positives"], c02["false_positives"], c02["false_negatives"]) == (240,120,120,0)
    assert_close("c01 precision", c01["precision"], 0.975, 1e-12)
    assert_close("c01 recall", c01["recall"], 0.975, 1e-12)
    assert_close("c01 f1", c01["f1"], 0.975, 1e-12)
    # 0.01 reproduces Task 3
    t3_iso = by["Isolation Forest (5 features)"]
    assert (c01["flagged_count"], c01["true_positives"], c01["false_positives"], c01["false_negatives"]) == (t3_iso["flagged_count"], t3_iso["true_positives"], t3_iso["false_positives"], t3_iso["false_negatives"])
    assert_close("c01 matches t3 precision", c01["precision"], t3_iso["precision"], 1e-12)
    assert_close("c01 matches t3 recall", c01["recall"], t3_iso["recall"], 1e-12)
    assert_close("c01 matches t3 f1", c01["f1"], t3_iso["f1"], 1e-12)

    # recommendation
    assert count_words(DEPLOYMENT_RECOMMENDATION) <= 120
    assert "10.577801" in DEPLOYMENT_RECOMMENDATION
    assert "Isolation Forest" in DEPLOYMENT_RECOMMENDATION
    assert "synthetic injected anomalies" in DEPLOYMENT_RECOMMENDATION.lower() or "synthetic injected anomalies" in DEPLOYMENT_RECOMMENDATION

    # Task 4 report
    report = REPORT_PATH
    before = report.read_text(encoding="utf-8")
    assert before.count("## Task 1 - Customer segmentation") == 1
    assert before.count("## Task 2 - Segment profiling and dimensionality reduction") == 1
    assert before.count(TASK3_HEADING) == 1
    assert before.count(TASK4_HEADING) == 1
    verify_report_task4(report, sens)
    section4 = render_task4_report(sens)
    upsert_task4_section(report, section4)
    after = report.read_text(encoding="utf-8")
    assert after == before
    verify_report_task4(report, sens)

    fake = before + "\n## Task 5 - Placeholder\n\nKeep me.\n"
    tmp = ROOT / "reports" / "_tmp_task4.md"
    tmp.write_text(fake, encoding="utf-8")
    try:
        upsert_task4_section(tmp, section4)
        updated = tmp.read_text(encoding="utf-8")
        assert updated.count(TASK4_HEADING) == 1
        assert "## Task 5 - Placeholder" in updated
        assert "Keep me." in updated
        assert updated.index(TASK4_HEADING) < updated.index("## Task 5 - Placeholder")
    finally:
        tmp.unlink(missing_ok=True)

    print("PASS test_anomaly_detection")
    for m in payload["methods"]:
        print(f"method={m['method']} flagged={m['flagged_count']} tp={m['true_positives']} fp={m['false_positives']} fn={m['false_negatives']} precision={m['precision']:.12f} recall={m['recall']:.12f} f1={m['f1']:.12f}")
    for r in rows:
        print(f"sensitivity contamination={r['contamination']:.3f} flagged={r['flagged_count']} tp={r['true_positives']} fp={r['false_positives']} fn={r['false_negatives']} precision={r['precision']:.12f} recall={r['recall']:.12f} f1={r['f1']:.12f}")


if __name__ == "__main__":
    main()

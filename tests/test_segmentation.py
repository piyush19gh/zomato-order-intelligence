from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.partC_segmentation import (  # noqa: E402
    DATA_PATH,
    FEATURES,
    K_RANGE,
    N_INIT,
    RANDOM_STATE,
    TASK1_HEADING,
    TASK2_HEADING,
    build_segment_profiles,
    components_for_variance,
    dunn_index_from_distance_matrix,
    evaluate_k_range,
    fit_kmeans,
    fit_pca_on_standardized,
    get_feature_matrix,
    load_customers,
    pairwise_distance_matrix,
    pca_variance_table,
    project_centroids,
    render_task1_report,
    render_task2_report,
    run_task1,
    run_task2,
    run_selected_k3,
    select_k,
    standardize_features,
    successive_wcss_reductions,
    upsert_task1_section,
    upsert_task2_section,
    validate_customer_data,
    verify_report,
    verify_report_task2,
    verify_standardization,
)


def assert_close(name, actual, expected, tol=1e-9):
    if abs(actual - expected) > tol:
        raise AssertionError(f"{name}: expected {expected}, got {actual}")


def main() -> None:
    # Dataset / feature contract
    df = load_customers(DATA_PATH)
    checks = validate_customer_data(df)
    assert checks["rows"] == 1800
    assert checks["unique_customer_ids"] == 1800
    assert checks["features"] == FEATURES
    assert checks["all_finite"] is True
    assert df["customer_id"].isna().sum() == 0
    assert df["customer_id"].duplicated().sum() == 0
    assert list(df.columns)[:2] == ["customer_id", "city"]  # excluded from clustering
    X = get_feature_matrix(df)
    assert X.shape == (1800, 4)
    assert np.isfinite(X).all()

    # Standardization
    X_scaled, scaler = standardize_features(X)
    std = verify_standardization(X_scaled)
    assert std["means_near_zero"] is True
    assert std["population_variances_near_one"] is True
    assert std["max_abs_mean"] < 1e-10
    assert std["max_abs_population_var_diff"] < 1e-10
    # manual check
    for j, f in enumerate(FEATURES):
        assert_close(f"mean[{f}]", float(X_scaled[:, j].mean()), 0.0, 1e-10)
        assert_close(f"pop_var[{f}]", float(X_scaled[:, j].var(ddof=0)), 1.0, 1e-10)

    # Manual Dunn-index verification on small hand-calculable synthetic example
    # Points: A(0,0), B(1,0) in cluster 0; C(5,0), D(6,0) in cluster 1
    # pairwise distances: AB=1, CD=1, AC=5, AD=6, BC=4, BD=5
    # min inter-cluster = min(AC,AD,BC,BD)=4 (between B and C)
    # max intra-cluster = max(AB,CD)=1
    # Dunn = 4/1 = 4
    toy = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [6.0, 0.0]])
    toy_labels = np.array([0, 0, 1, 1])
    toy_dm = pairwise_distance_matrix(toy)
    toy_dunn = dunn_index_from_distance_matrix(toy_dm, toy_labels)
    assert toy_dunn["valid"] is True
    assert_close("toy min intercluster", toy_dunn["min_intercluster_distance"], 4.0, 1e-12)
    assert_close("toy max intracluster", toy_dunn["max_intracluster_distance"], 1.0, 1e-12)
    assert_close("toy dunn", toy_dunn["dunn_index"], 4.0, 1e-12)
    assert toy_dunn["min_intercluster_pair"] in [(0, 1), (1, 0)]

    # singleton/degenerate handling
    singleton_labels = np.array([0, 1, 1, 1])
    # cluster 0 singleton => intra for cluster 0 ignored; denominator from cluster 1
    # cluster 1 points: (1,0),(5,0),(6,0) max intra = 5
    # min inter = min distance from (0,0) to cluster1 = 1
    single_dunn = dunn_index_from_distance_matrix(toy_dm, singleton_labels)
    assert single_dunn["valid"] is True
    assert_close("singleton min inter", single_dunn["min_intercluster_distance"], 1.0, 1e-12)
    assert_close("singleton max intra", single_dunn["max_intracluster_distance"], 5.0, 1e-12)
    assert_close("singleton dunn", single_dunn["dunn_index"], 0.2, 1e-12)
    assert single_dunn["singleton_clusters"] == [0]

    # All six K configurations on real standardized data
    results, dm = evaluate_k_range(X_scaled)
    assert [r["k"] for r in results] == K_RANGE == [2, 3, 4, 5, 6, 7]
    assert len(results) == 6
    assert dm.shape == (1800, 1800)
    # symmetric diagonal zero
    assert_close("dm diagonal", float(np.max(np.abs(np.diag(dm)))), 0.0, 1e-12)
    assert_close("dm symmetry", float(np.max(np.abs(dm - dm.T))), 0.0, 1e-12)

    seen_labels = set()
    for r in results:
        assert r["n_clusters_observed"] == r["k"]
        sizes = r["cluster_sizes"]
        assert sum(sizes.values()) == 1800
        assert all(v > 0 for v in sizes.values())
        assert set(sizes.keys()) == set(range(r["k"]))
        assert np.isfinite(r["wcss_inertia"]) and r["wcss_inertia"] > 0
        assert np.isfinite(r["dunn_index"])
        assert r["dunn_index"] > 0
        assert np.isfinite(r["min_intercluster_distance"])
        assert np.isfinite(r["max_intracluster_distance"])
        assert r["max_intracluster_distance"] > 0
        assert r["min_intercluster_distance"] > 0
        # direct formula
        assert_close(f"K={r['k']} dunn formula", r["dunn_index"], r["min_intercluster_distance"] / r["max_intracluster_distance"], 1e-12)
        # label coverage confirmed via fit
        model = fit_kmeans(X_scaled, r["k"], n_init=N_INIT, random_state=RANDOM_STATE)
        labels = model.labels_
        assert set(np.unique(labels)) == set(range(r["k"]))
        assert len(labels) == 1800
        seen_labels.add(tuple(sorted(np.unique(labels).tolist())))
        # recompute dunn from same distance matrix and labels matches
        d2 = dunn_index_from_distance_matrix(dm, labels)
        assert_close(f"K={r['k']} dunn recomputed", d2["dunn_index"], r["dunn_index"], 1e-12)
        assert_close(f"K={r['k']} inter recomputed", d2["min_intercluster_distance"], r["min_intercluster_distance"], 1e-12)
        assert_close(f"K={r['k']} intra recomputed", d2["max_intracluster_distance"], r["max_intracluster_distance"], 1e-12)
        assert_close(f"K={r['k']} inertia", float(model.inertia_), r["wcss_inertia"], 1e-6)
    assert len(seen_labels) >= 1

    # Selection validity
    reductions = successive_wcss_reductions(results)
    assert len(reductions) == 5
    assert all(r["absolute_reduction"] > 0 for r in reductions)
    selection = select_k(results, reductions)
    assert selection["selected_k"] in K_RANGE
    assert selection["elbow_k"] in K_RANGE
    assert selection["dunn_best_k"] in K_RANGE
    assert isinstance(selection["justification"], str) and len(selection["justification"]) > 20

    # Real payload + report persistence/idempotency
    payload = run_task1()
    assert payload["selection"]["selected_k"] == selection["selected_k"]
    report_path = ROOT / "reports" / "partC_customer_intelligence.md"
    # existing report should already be valid
    verify_report(report_path, payload)
    before = report_path.read_text(encoding="utf-8")
    assert before.count(TASK1_HEADING) == 1
    # section-safe idempotency
    section = render_task1_report(payload)
    upsert_task1_section(report_path, section)
    after = report_path.read_text(encoding="utf-8")
    assert before == after
    verify_report(report_path, payload)
    assert after.count(TASK1_HEADING) == 1
    # upsert into fake report containing another section preserves order
    fake = "# Part C - Customer intelligence\n\n" + section + "\n## Task 2 - Segment profiling\n\nPlaceholder.\n"
    tmp = ROOT / "reports" / "_tmp_task1_report.md"
    tmp.write_text(fake, encoding="utf-8")
    try:
        upsert_task1_section(tmp, section)
        updated = tmp.read_text(encoding="utf-8")
        assert updated.count(TASK1_HEADING) == 1
        assert "## Task 2 - Segment profiling" in updated
        assert updated.index(TASK1_HEADING) < updated.index("## Task 2 - Segment profiling")
        assert "Placeholder." in updated
    finally:
        if tmp.exists():
            tmp.unlink()

    print("PASS test_segmentation")
    print(f"selected_k={selection['selected_k']} elbow_k={selection['elbow_k']} dunn_best_k={selection['dunn_best_k']}")
    for r in results:
        print(f"K={r['k']} WCSS={r['wcss_inertia']:.6f} Dunn={r['dunn_index']:.12f} inter={r['min_intercluster_distance']:.6f} intra={r['max_intracluster_distance']:.6f}")

    # ---------------- Task 2 ----------------
    selected = run_selected_k3(df)
    assert selected["selected_k"] == 3
    assert_close("selected_k3_wcss", selected["wcss"], 900.642647, 1e-3)
    labels3 = selected["labels"]
    assert len(labels3) == 1800
    assert set(np.unique(labels3)) == {0, 1, 2}

    profiles = build_segment_profiles(df, labels3)
    assert len(profiles) == 3
    assert sum(p["customer_count"] for p in profiles) == 1800
    assert abs(sum(p["customer_pct"] for p in profiles) - 100.0) < 1e-9
    names = {p["segment_name"] for p in profiles}
    assert len(names) == 3
    assert "Promo-driven high-frequency regulars" in names
    assert "Late-night high-AOV convenience seekers" in names
    assert "Low-frequency budget mainstream users" in names
    for p in profiles:
        assert isinstance(p["recommended_action"], str) and len(p["recommended_action"]) >= 30
        # manually verify means from original unscaled data
        g = df.loc[labels3 == p["cluster_id"]]
        assert len(g) == p["customer_count"]
        assert_close(f"pct c{p['cluster_id']}", p["customer_pct"], len(g)/1800*100, 1e-9)
        for f, key in [("monthly_orders","monthly_orders_mean"),("avg_order_value_inr","avg_order_value_inr_mean"),("promo_share","promo_share_mean"),("late_night_share","late_night_share_mean")]:
            assert_close(f"{key} c{p['cluster_id']}", p[key], float(g[f].mean()), 1e-9)
    # business-name grounding checks
    by_name = {p["segment_name"]: p for p in profiles}
    hi = by_name["Promo-driven high-frequency regulars"]
    late = by_name["Late-night high-AOV convenience seekers"]
    low = by_name["Low-frequency budget mainstream users"]
    assert hi["monthly_orders_mean"] > 7 and hi["promo_share_mean"] > 0.35
    assert late["avg_order_value_inr_mean"] > 550 and late["late_night_share_mean"] > 0.25
    assert low["monthly_orders_mean"] < 4 and low["promo_share_mean"] < 0.20 and low["avg_order_value_inr_mean"] < 350

    # PCA
    pca, X_pca = fit_pca_on_standardized(selected["X_scaled"], n_components=4)
    var_rows = pca_variance_table(pca)
    assert len(var_rows) == 4
    total = float(np.sum(pca.explained_variance_ratio_))
    assert abs(total - 1.0) <= 1e-6
    cum = 0.0
    for i, row in enumerate(var_rows, start=1):
        assert row["component"] == i
        assert row["explained_variance_ratio"] > 0
        cum += row["explained_variance_ratio"]
        assert_close(f"cum pc{i}", row["cumulative_explained_variance"], cum, 1e-12)
    assert_close("pc1", var_rows[0]["explained_variance_ratio"], 0.534105293222, 1e-9)
    assert_close("pc2", var_rows[1]["explained_variance_ratio"], 0.404573495904, 1e-9)
    assert components_for_variance(pca, 0.95) == 3
    assert var_rows[1]["cumulative_explained_variance"] < 0.95
    assert var_rows[2]["cumulative_explained_variance"] >= 0.95

    centroid_rows = project_centroids(pca, selected["model"], X_pca, labels3)
    assert len(centroid_rows) == 3
    for row in centroid_rows:
        assert row["matches_mean"] is True
        assert row["max_abs_diff"] <= 1e-6
        mask = labels3 == row["cluster_id"]
        mean_pt = X_pca[mask].mean(axis=0)
        projected = pca.transform(selected["model"].cluster_centers_[row["cluster_id"]:row["cluster_id"]+1])[0]
        assert np.allclose(projected, row["centroid_full"], atol=1e-9)
        assert np.allclose(projected, mean_pt, atol=1e-6)
        assert_close(f"pc1 c{row['cluster_id']}", row["pc1"], float(projected[0]), 1e-12)
        assert_close(f"pc2 c{row['cluster_id']}", row["pc2"], float(projected[1]), 1e-12)

    task2 = run_task2(selected)
    assert task2["n_components_95"] == 3
    assert abs(task2["total_explained_variance"] - 1.0) <= 1e-6
    lim = task2["limitations"].strip()
    parts = [p for p in lim.split('. ') if p.strip()]
    # should end up as exactly 2 sentences
    assert lim.endswith('.')
    assert len(parts) == 2
    assert "93.87 percent" in lim
    assert "97.24 percent" in lim

    # report preservation/idempotency for Task 1 + Task 2
    report_path = ROOT / "reports" / "partC_customer_intelligence.md"
    before = report_path.read_text(encoding="utf-8")
    assert before.count(TASK1_HEADING) == 1
    sec2 = render_task2_report(task2)
    upsert_task2_section(report_path, sec2)
    after = report_path.read_text(encoding="utf-8")
    assert after.count(TASK1_HEADING) == 1
    assert after.count(TASK2_HEADING) == 1
    assert after.index(TASK1_HEADING) < after.index(TASK2_HEADING)
    verify_report_task2(report_path, task2)
    # idempotent
    upsert_task2_section(report_path, sec2)
    after2 = report_path.read_text(encoding="utf-8")
    assert after2 == after
    # Task 1 block still contains selected K line
    assert "**Selected K = 3**" in after2

    print("PASS test_segmentation_task2")


if __name__ == "__main__":
    main()

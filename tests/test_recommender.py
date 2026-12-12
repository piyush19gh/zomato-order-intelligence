from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.partC_recommender import (  # noqa: E402
    DATA_PATH,
    REPORT_PATH,
    TASK5_HEADING,
    TARGET_USERS,
    TEST_SIZE,
    ItemBasedCF,
    compute_sparsity,
    evaluate_model,
    load_interactions,
    render_task5_report,
    rmse,
    run_task5,
    split_ratings,
    upsert_task5_section,
    validate_interactions,
    verify_report_task5,
)


def assert_close(name, actual, expected, tol=1e-9):
    if abs(actual - expected) > tol:
        raise AssertionError(f"{name}: expected {expected}, got {actual}")


def main():
    df = load_interactions(DATA_PATH)
    checks = validate_interactions(df)
    assert checks["rows"] == 19694
    assert checks["n_users"] == 2996
    assert checks["n_restaurants"] == 80
    assert checks["rating_min"] == 1
    assert checks["rating_max"] == 5
    assert checks["missing_values"] == 0
    assert checks["duplicate_user_item_pairs"] == 0

    sp = compute_sparsity(df)
    assert sp["n_users"] == 2996
    assert sp["n_restaurants"] == 80
    assert sp["possible_interactions"] == 239680
    assert sp["observed_ratings"] == 19694
    assert sp["missing_entries"] == 219986
    assert_close("sparsity", sp["sparsity"], 1 - (19694 / (2996 * 80)), 1e-12)
    assert_close("sparsity_pct", sp["sparsity_pct"], sp["sparsity"] * 100, 1e-12)

    # split integrity
    train_df, test_df = split_ratings(df, TEST_SIZE, 42)
    assert len(train_df) + len(test_df) == len(df)
    assert len(test_df) == 3939
    assert len(train_df) == 15755
    assert set(train_df.index).isdisjoint(set(test_df.index))
    assert (set(train_df.index) | set(test_df.index)) == set(df.index)
    # deterministic
    train_df2, test_df2 = split_ratings(df, TEST_SIZE, 42)
    assert train_df.index.equals(train_df2.index)
    assert test_df.index.equals(test_df2.index)

    # training-only model properties
    model = ItemBasedCF(train_df)
    # means from training only
    for uid, grp in train_df.groupby("user_id"):
        assert_close(f"user_mean_{uid}", model.user_means[int(uid)], float(grp["rating"].mean()), 1e-12)
    assert_close("global_mean", model.global_mean, float(train_df["rating"].mean()), 1e-12)
    # no test-only user means required; but users present should match training users
    assert set(model.user_means.keys()) == set(train_df["user_id"].unique())

    # centered matrix and observed mask
    # unrated entries are zero in centered matrix but observed mask false
    ui = model.user_index[next(iter(model.user_index))]
    row_obs = model.observed_mask[ui]
    row_centered = model.centered_matrix[ui]
    # unrated positions are 0 and mask false
    assert np.all(row_centered[~row_obs] == 0.0)
    # observed positions equal rating-user_mean
    uid0 = model.user_ids[ui]
    mean0 = model.user_means[int(uid0)]
    for rid, rv in model.user_train_ratings[int(uid0)].items():
        j = model.item_index[int(rid)]
        assert model.observed_mask[ui, j] == True
        assert_close(f"centered_{uid0}_{rid}", float(model.centered_matrix[ui, j]), rv - mean0, 1e-12)

    # similarity matrix shape/properties
    n_items = len(model.item_ids)
    assert model.similarity.shape == (n_items, n_items)
    assert np.allclose(np.diag(model.similarity), 1.0)
    # symmetric
    assert np.allclose(model.similarity, model.similarity.T, atol=1e-12)

    # manual weighted prediction on synthetic data
    syn = pd.DataFrame([
        {"user_id": 1, "restaurant_id": 10, "rating": 5},
        {"user_id": 1, "restaurant_id": 20, "rating": 3},
        {"user_id": 1, "restaurant_id": 30, "rating": 4},
        {"user_id": 2, "restaurant_id": 10, "rating": 1},
        {"user_id": 2, "restaurant_id": 20, "rating": 5},
        {"user_id": 2, "restaurant_id": 30, "rating": 2},
        {"user_id": 3, "restaurant_id": 10, "rating": 4},
        {"user_id": 3, "restaurant_id": 20, "rating": 2},
        # user 3 did not rate 30; target
    ])
    m = ItemBasedCF(syn)
    pred = m.predict_one(3, 30)
    # manual calc
    # means
    mean1 = (5+3+4)/3
    mean2 = (1+5+2)/3
    mean3 = (4+2)/2
    assert_close("mean3", m.user_means[3], mean3, 1e-12)
    # centered columns for items 10,20,30
    # rows users 1,2,3 in sorted order
    # item10: [5-4, 1-8/3, 4-3] = [1, -5/3, 1]
    # item20: [3-4, 5-8/3, 2-3] = [-1, 7/3, -1]
    # item30: [4-4, 2-8/3, 0] = [0, -2/3, 0] (unrated by user3 => 0)
    v10 = np.array([5-mean1, 1-mean2, 4-mean3], dtype=float)
    v20 = np.array([3-mean1, 5-mean2, 2-mean3], dtype=float)
    v30 = np.array([4-mean1, 2-mean2, 0.0], dtype=float)
    def cos(a,b):
        return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    s30_10 = cos(v30,v10)
    s30_20 = cos(v30,v20)
    # only items rated by user3 are 10 and 20, both positive?
    assert s30_10 > 0
    # s30_20 may be positive or negative; compute manually
    expected_num = 0.0
    expected_den = 0.0
    for sim, item, rv in [(s30_10,10,4),(s30_20,20,2)]:
        if sim > 0:
            expected_num += sim * (rv-mean3)
            expected_den += abs(sim)
    expected = mean3 + (expected_num/expected_den if expected_den else 0.0)
    assert_close("manual_pred", pred, expected, 1e-12)

    # positive-neighbour filtering / max 10 / tie-breaking by smaller restaurant_id
    # build synthetic where similarities tie
    syn2 = pd.DataFrame([
        {"user_id":1,"restaurant_id":1,"rating":5},
        {"user_id":1,"restaurant_id":2,"rating":5},
        {"user_id":2,"restaurant_id":1,"rating":5},
        {"user_id":2,"restaurant_id":2,"rating":5},
        {"user_id":2,"restaurant_id":3,"rating":5},
    ])
    m2 = ItemBasedCF(syn2)
    # user 1 has no training ratings for item 3? user 1 rated 1,2 only; predict item 3
    # neighbors are items 1 and 2: identical vectors => tie similarity
    p2 = m2.predict_one(1,3)
    # both similarities equal; order by smaller restaurant_id means item1 then item2; but average same here
    assert np.isfinite(p2)

    # explicit tie-breaking in recommendation ordering: when rounded predictions tie, smaller restaurant_id first
    # create model where predictions equal
    syn3 = pd.DataFrame([
        {"user_id":1,"restaurant_id":10,"rating":4},
        {"user_id":2,"restaurant_id":10,"rating":4},
    ])
    m3 = ItemBasedCF(syn3)
    recs = m3.recommend_for_user(1, {10}, top_n=5)
    ids = [r["restaurant_id"] for r in recs]
    # all unseen restaurants 1..9,11..80? but model only knows items from training (10 only) -> only item 10 exists
    # so use full-model-like scenario: train has many items
    syn4_rows = []
    # user 1 rates item 1 only
    syn4_rows.append({"user_id":1,"restaurant_id":1,"rating":4})
    # add other users rating items 2..12 with same pattern so similarities tie / predictions tie
    for rid in range(1, 13):
        syn4_rows.append({"user_id":2,"restaurant_id":rid,"rating":3})
    syn4 = pd.DataFrame(syn4_rows)
    m4 = ItemBasedCF(syn4)
    recs4 = m4.recommend_for_user(1, {1}, top_n=5)
    ids4 = [r["restaurant_id"] for r in recs4]
    # should be sorted by rounded pred desc then smaller restaurant_id; with ties -> smaller ids
    # ensure tie-break by restaurant_id is satisfied
    rounded = [r["predicted_rating_rounded_6dp"] for r in recs4]
    for i in range(len(recs4)-1):
        a,b = recs4[i], recs4[i+1]
        assert (a["predicted_rating_rounded_6dp"] > b["predicted_rating_rounded_6dp"]) or (
            a["predicted_rating_rounded_6dp"] == b["predicted_rating_rounded_6dp"] and a["restaurant_id"] < b["restaurant_id"])

    # fallback rules
    # user with no training ratings
    assert_close("fallback_no_user", m.predict_one(999, 10), m.global_mean, 1e-12)
    # no positive-similarity neighbour: isolated target item
    syn5 = pd.DataFrame([
        {"user_id":1,"restaurant_id":1,"rating":5},
        {"user_id":1,"restaurant_id":2,"rating":1},
        {"user_id":2,"restaurant_id":3,"rating":4}, # item3 unrelated
    ])
    m5 = ItemBasedCF(syn5)
    # predict for user1 on item3: user1 rated 1,2; similarities of 3 with 1,2 likely zero/negative
    pred5 = m5.predict_one(1,3)
    # compute manually
    u1mean = m5.user_means[1]
    # check neighbors
    t = m5.item_index[3]
    nbs=[]
    for rid, rv in m5.user_train_ratings[1].items():
        j=m5.item_index[rid]
        s=float(m5.similarity[t,j])
        if s>0: nbs.append(s)
    if not nbs:
        assert_close("fallback_no_positive_neighbor", pred5, u1mean, 1e-12)

    # max 10 neighbors (selection logic) - direct crafted instance
    mm = ItemBasedCF.__new__(ItemBasedCF)
    mm.global_mean = 3.0
    mm.user_means = {1: 3.0}
    # user rated 12 items
    mm.user_train_ratings = {1: {i: float(i % 5 + 1) for i in range(1, 13)}}
    mm.item_index = {i: idx for idx, i in enumerate(list(range(1, 13)) + [100])}
    mm.item_ids = np.array(list(range(1, 13)) + [100])
    mm.user_index = {1: 0}
    # similarities: target 100 has positive sims to all 12, descending by item id for clarity
    n = len(mm.item_ids)
    sim = np.eye(n)
    target_idx = mm.item_index[100]
    # give sims 0.12 down to 0.01 for items 1..12
    for item in range(1, 13):
        j = mm.item_index[item]
        s = 0.13 - item * 0.01  # 0.12..0.01
        sim[target_idx, j] = s
        sim[j, target_idx] = s
    mm.similarity = sim
    pred6 = mm.predict_one(1, 100)
    cands = []
    for rid, rv in mm.user_train_ratings[1].items():
        j = mm.item_index[rid]
        s = float(mm.similarity[target_idx, j])
        if s > 0:
            cands.append((s, rid, rv))
    cands.sort(key=lambda x: (-x[0], x[1]))
    assert len(cands) == 12
    top10 = cands[:10]
    assert len(top10) == 10
    # ensure 11th/12th would be items with smallest sims (11,12)
    assert [c[1] for c in top10] == list(range(1, 11))
    num2 = sum(s * (rv - 3.0) for s, _, rv in top10)
    den2 = sum(abs(s) for s, _, _ in top10)
    expected6 = 3.0 + num2 / den2
    assert_close("max10", pred6, expected6, 1e-12)
    # confirm using all 12 differs
    num_all = sum(s * (rv - 3.0) for s, _, rv in cands)
    den_all = sum(abs(s) for s, _, _ in cands)
    pred_all = 3.0 + num_all / den_all
    assert abs(pred6 - pred_all) > 1e-9

    # full run evaluation
    payload = run_task5()
    ev = payload["eval"]
    assert payload["split_info"]["n_train"] == 15755
    assert payload["split_info"]["n_test"] == 3939
    assert payload["split_info"]["index_overlap"] == 0
    assert payload["split_info"]["index_union_equals_all"] is True
    assert ev["global_rmse"] > ev["item_rmse"]
    # reference bounds
    assert 1.10 < ev["global_rmse"] < 1.25
    assert 0.85 < ev["item_rmse"] < 1.05
    # manual rmse reproduction
    actuals = payload["test_df"]["rating"].astype(float).to_numpy()
    global_preds = np.full(len(actuals), payload["model"].global_mean)
    item_preds = np.array([payload["model"].predict_one(int(u),int(i)) for u,i in zip(payload["test_df"]["user_id"], payload["test_df"]["restaurant_id"])])
    assert_close("global_rmse_manual", rmse(actuals, global_preds), ev["global_rmse"], 1e-12)
    assert_close("item_rmse_manual", rmse(actuals, item_preds), ev["item_rmse"], 1e-12)

    # final recommendations
    recs = payload["recommendations"]
    expected_ids = {1:[71,58,56,46,6], 2:[42,68,10,8,59], 3:[1,11,12,13,14]}
    for uid in TARGET_USERS:
        got = [r["restaurant_id"] for r in recs[uid]]
        assert got == expected_ids[uid], (uid, got)
        # exclude already-rated
        rated = set(df[df["user_id"]==uid]["restaurant_id"].astype(int))
        assert rated.isdisjoint(set(got))
        # rounded to 6 dp and tie ordering
        for i in range(len(recs[uid])-1):
            a,b=recs[uid][i], recs[uid][i+1]
            assert (a["predicted_rating_rounded_6dp"] > b["predicted_rating_rounded_6dp"]) or (
                a["predicted_rating_rounded_6dp"] == b["predicted_rating_rounded_6dp"] and a["restaurant_id"] < b["restaurant_id"])
    # user 3 all 4.0
    assert all(abs(r["predicted_rating_rounded_6dp"] - 4.0) < 1e-9 for r in recs[3])

    # report checks
    report = REPORT_PATH
    before = report.read_text(encoding="utf-8")
    for h in ["## Task 1 - Customer segmentation", "## Task 2 - Segment profiling and dimensionality reduction", "## Task 3 - Anomaly detection", "## Task 4 - Sensitivity and limits", TASK5_HEADING]:
        assert before.count(h) == 1
    verify_report_task5(report, payload)
    section = render_task5_report(payload)
    upsert_task5_section(report, section)
    after = report.read_text(encoding="utf-8")
    assert after == before
    verify_report_task5(report, payload)

    # idempotent placeholder
    fake = before + "\n## Task 6 - Placeholder\n\nKeep me.\n"
    tmp = ROOT / "reports" / "_tmp_task5.md"
    tmp.write_text(fake, encoding="utf-8")
    try:
        upsert_task5_section(tmp, section)
        updated = tmp.read_text(encoding="utf-8")
        assert updated.count(TASK5_HEADING) == 1
        assert "## Task 6 - Placeholder" in updated
        assert "Keep me." in updated
        assert updated.index(TASK5_HEADING) < updated.index("## Task 6 - Placeholder")
    finally:
        tmp.unlink(missing_ok=True)

    print("PASS test_recommender")
    print(f"global_rmse={ev['global_rmse']:.12f} item_rmse={ev['item_rmse']:.12f}")
    for uid in TARGET_USERS:
        print(uid, [r["restaurant_id"] for r in recs[uid]], [f"{r['predicted_rating_rounded_6dp']:.6f}" for r in recs[uid]])


if __name__ == "__main__":
    main()

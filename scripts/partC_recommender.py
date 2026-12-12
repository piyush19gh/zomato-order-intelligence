from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "interactions.csv"
REPORT_PATH = ROOT / "reports" / "partC_customer_intelligence.md"

TASK5_HEADING = "## Task 5 - Item-based collaborative filtering"
RANDOM_STATE = 42
TEST_SIZE = 0.2
TOP_K_NEIGHBORS = 10
TOP_N_RECS = 5
TARGET_USERS = [1, 2, 3]


def load_interactions(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def validate_interactions(df: pd.DataFrame) -> dict:
    required = ["user_id", "restaurant_id", "rating"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df[required].isna().any().any():
        raise ValueError("Missing values found in interactions data")
    dup = int(df.duplicated(subset=["user_id", "restaurant_id"]).sum())
    if dup != 0:
        raise ValueError(f"Duplicate user-item pairs found: {dup}")
    return {
        "rows": int(len(df)),
        "n_users": int(df["user_id"].nunique()),
        "n_restaurants": int(df["restaurant_id"].nunique()),
        "rating_min": int(df["rating"].min()),
        "rating_max": int(df["rating"].max()),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_user_item_pairs": dup,
    }


def compute_sparsity(df: pd.DataFrame) -> dict:
    n_users = int(df["user_id"].nunique())
    n_restaurants = int(df["restaurant_id"].nunique())
    observed = int(len(df[["user_id", "restaurant_id"]].drop_duplicates()))
    possible = n_users * n_restaurants
    missing_entries = possible - observed
    sparsity = 1 - (observed / possible)
    return {
        "n_users": n_users,
        "n_restaurants": n_restaurants,
        "possible_interactions": int(possible),
        "observed_ratings": observed,
        "missing_entries": int(missing_entries),
        "sparsity": float(sparsity),
        "sparsity_pct": float(sparsity * 100),
    }


def split_ratings(df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    # preserve original input order before splitting (no pre-sort); train_test_split handles random holdout
    train_df, test_df = train_test_split(df.copy(), test_size=test_size, random_state=random_state, shuffle=True)
    return train_df.copy(), test_df.copy()


class ItemBasedCF:
    def __init__(self, train_df: pd.DataFrame):
        self.train_df = train_df.copy()
        self.user_ids = np.array(sorted(train_df["user_id"].unique()))
        self.item_ids = np.array(sorted(train_df["restaurant_id"].unique()))
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        self.item_index = {it: i for i, it in enumerate(self.item_ids)}
        self.global_mean = float(train_df["rating"].mean())
        self.user_means = {}
        self.user_train_ratings = {}
        self.observed_mask = None
        self.centered_matrix = None
        self.similarity = None
        self._fit()

    def _fit(self):
        n_users = len(self.user_ids)
        n_items = len(self.item_ids)
        rating_mat = np.zeros((n_users, n_items), dtype=float)
        observed = np.zeros((n_users, n_items), dtype=bool)

        for uid, grp in self.train_df.groupby("user_id"):
            ui = self.user_index[uid]
            ratings = grp["rating"].astype(float)
            mean = float(ratings.mean())
            self.user_means[uid] = mean
            item_ids = grp["restaurant_id"].to_numpy()
            vals = ratings.to_numpy()
            self.user_train_ratings[uid] = {int(i): float(r) for i, r in zip(item_ids, vals)}
            idxs = [self.item_index[int(i)] for i in item_ids]
            rating_mat[ui, idxs] = vals
            observed[ui, idxs] = True

        centered = np.zeros((n_users, n_items), dtype=float)
        for uid, ui in self.user_index.items():
            mean = self.user_means[uid]
            row_obs = observed[ui]
            centered[ui, row_obs] = rating_mat[ui, row_obs] - mean
            # unrated remain 0; observed mask retained separately
        self.observed_mask = observed
        self.centered_matrix = centered

        # item-item cosine similarity between centred restaurant columns
        # columns are items; shape (n_users, n_items) -> transpose not needed, cosine_similarity on columns by passing .T
        # cosine_similarity expects samples as rows; to get item-item we pass item vectors as rows
        item_vectors = centered.T  # (n_items, n_users)
        sim = cosine_similarity(item_vectors)
        # numerical cleanup
        sim = np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(sim, 1.0)
        self.similarity = sim

    def predict_one(self, user_id: int, restaurant_id: int) -> float:
        # user with no training ratings
        if user_id not in self.user_means:
            return float(self.global_mean)
        user_mean = float(self.user_means[user_id])
        # restaurant unseen in training similarity space
        if restaurant_id not in self.item_index:
            return user_mean
        target_idx = self.item_index[restaurant_id]
        user_ratings = self.user_train_ratings.get(user_id, {})
        # consider restaurants rated by u in training, excluding target
        candidates = []
        for rated_item, rated_value in user_ratings.items():
            if rated_item == restaurant_id:
                continue
            j = self.item_index.get(rated_item)
            if j is None:
                continue
            sim = float(self.similarity[target_idx, j])
            if sim > 0:  # strictly positive
                candidates.append((sim, int(rated_item), float(rated_value)))
        # tie-break by descending similarity, then smaller restaurant_id
        candidates.sort(key=lambda x: (-x[0], x[1]))
        neighbors = candidates[:TOP_K_NEIGHBORS]
        if not neighbors:
            return user_mean
        num = sum(sim * (rv - user_mean) for sim, _item, rv in neighbors)
        den = sum(abs(sim) for sim, _item, _rv in neighbors)
        if den == 0:
            return user_mean
        return float(user_mean + (num / den))

    def recommend_for_user(self, user_id: int, all_rated_by_user: set[int], top_n: int = TOP_N_RECS) -> list[dict]:
        # exclude every restaurant already rated by that user anywhere in original dataset
        candidates = []
        for rid in self.item_ids:
            rid_int = int(rid)
            if rid_int in all_rated_by_user:
                continue
            pred = self.predict_one(int(user_id), rid_int)
            pred_rounded = round(pred + 1e-12, 6)  # stable rounding
            # rank by rounded prediction desc, tie by smaller restaurant_id
            candidates.append({
                "user_id": int(user_id),
                "restaurant_id": rid_int,
                "predicted_rating": float(pred),
                "predicted_rating_rounded_6dp": float(f"{pred_rounded:.6f}"),
            })
        candidates.sort(key=lambda x: (-x["predicted_rating_rounded_6dp"], x["restaurant_id"]))
        return candidates[:top_n]


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def evaluate_model(model: ItemBasedCF, test_df: pd.DataFrame) -> dict:
    actuals = test_df["rating"].astype(float).to_numpy()
    global_preds = np.full(len(test_df), model.global_mean, dtype=float)
    item_preds = np.array([
        model.predict_one(int(u), int(i))
        for u, i in zip(test_df["user_id"], test_df["restaurant_id"])
    ], dtype=float)
    global_rmse = rmse(actuals, global_preds)
    item_rmse = rmse(actuals, item_preds)
    improvement = global_rmse - item_rmse
    improvement_pct = (improvement / global_rmse * 100) if global_rmse != 0 else 0.0
    return {
        "n_test": int(len(test_df)),
        "global_rmse": float(global_rmse),
        "item_rmse": float(item_rmse),
        "absolute_improvement": float(improvement),
        "percent_improvement": float(improvement_pct),
        "global_predictions": global_preds,
        "item_predictions": item_preds,
        "actuals": actuals,
    }


def run_task5() -> dict:
    df = load_interactions(DATA_PATH)
    checks = validate_interactions(df)
    sparsity = compute_sparsity(df)

    train_df, test_df = split_ratings(df, TEST_SIZE, RANDOM_STATE)
    # split integrity
    split_info = {
        "n_total": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "test_fraction": float(len(test_df) / len(df)),
        "train_fraction": float(len(train_df) / len(df)),
        "random_state": RANDOM_STATE,
        "overlap_rows": int(len(pd.merge(train_df.reset_index(drop=True), test_df.reset_index(drop=True), how="inner"))),
    }
    # ensure no row leakage by original index coverage
    all_idx = set(df.index)
    train_idx = set(train_df.index)
    test_idx = set(test_df.index)
    split_info["index_overlap"] = int(len(train_idx & test_idx))
    split_info["index_union_equals_all"] = (train_idx | test_idx) == all_idx
    split_info["index_counts_sum"] = int(len(train_idx) + len(test_idx))

    model = ItemBasedCF(train_df)
    eval_result = evaluate_model(model, test_df)

    # full refit on all ratings
    full_model = ItemBasedCF(df)
    original_rated = {int(uid): set(grp["restaurant_id"].astype(int).tolist()) for uid, grp in df.groupby("user_id")}
    recommendations = {}
    for uid in TARGET_USERS:
        recs = full_model.recommend_for_user(uid, original_rated.get(uid, set()), TOP_N_RECS)
        recommendations[uid] = recs

    return {
        "df": df,
        "checks": checks,
        "sparsity": sparsity,
        "train_df": train_df,
        "test_df": test_df,
        "split_info": split_info,
        "model": model,
        "eval": eval_result,
        "full_model": full_model,
        "recommendations": recommendations,
    }


def render_task5_report(payload: dict) -> str:
    checks = payload["checks"]
    sp = payload["sparsity"]
    split = payload["split_info"]
    ev = payload["eval"]
    recs = payload["recommendations"]
    lines = []
    lines.append(TASK5_HEADING)
    lines.append("")
    lines.append("### Dataset and sparsity")
    lines.append("")
    lines.append(f"- `data/interactions.csv` verified: {checks['rows']} rating rows, {checks['n_users']} unique users, {checks['n_restaurants']} unique restaurants, rating range {checks['rating_min']}-{checks['rating_max']}, missing values {checks['missing_values']}, duplicate user-item pairs {checks['duplicate_user_item_pairs']}.")
    lines.append(f"- Full user-restaurant matrix dimensions: **{sp['n_users']} users x {sp['n_restaurants']} restaurants = {sp['possible_interactions']} possible interactions**.")
    lines.append(f"- Observed ratings (unique user-item pairs): **{sp['observed_ratings']}**. Missing entries: **{sp['missing_entries']}**.")
    lines.append(f"- Sparsity = 1 - observed / (users * restaurants) = 1 - {sp['observed_ratings']} / {sp['possible_interactions']} = **{sp['sparsity']:.12f}** ({sp['sparsity_pct']:.6f}%).")
    lines.append("- `interactions.user_id` was not joined to `customers.customer_id` (different identifier spaces).")
    lines.append("")
    lines.append("### Split and evaluation protocol")
    lines.append("")
    lines.append(f"- Individual ratings held out with `train_test_split(test_size={TEST_SIZE}, random_state={RANDOM_STATE}, shuffle=True)` on the original input order (no pre-sort).")
    lines.append(f"- Split sizes: train={split['n_train']} ratings ({split['train_fraction']*100:.4f}%), test={split['n_test']} ratings ({split['test_fraction']*100:.4f}%). Index overlap={split['index_overlap']}; train+test index union covers all rows={split['index_union_equals_all']}.")
    lines.append("- User-restaurant matrix built from training ratings only. User means and global training mean computed from training ratings only. Similarities fit on training only and used for both RMSE calculations.")
    lines.append("- Each user's mean was subtracted from that user's observed training ratings (mean-centering). Unrated entries were represented as 0 in the centered matrix, with a separate observed-rating mask retained; missing ratings were not treated as actual zero-star ratings.")
    lines.append("- Item-item cosine similarity computed between centered restaurant columns (`sklearn.metrics.pairwise.cosine_similarity` on item vectors).")
    lines.append("")
    lines.append("### Prediction rule (exact)")
    lines.append("")
    lines.append("- For user *u* and target restaurant *i*: consider restaurants rated by *u* in training excluding *i*; keep strictly positive cosine similarities; select at most 10 neighbours by descending similarity, tie-broken by smaller `restaurant_id`.")
    lines.append("- Predict `user_mean_u + sum(sim(i,j) * (r_u,j - user_mean_u)) / sum(abs(sim(i,j)))` over selected neighbours.")
    lines.append("- Fallbacks: if no positive-similarity neighbour exists, return the user's training mean; if the user has no training ratings, return the global training mean.")
    lines.append("- No rating clipping, no similarity shrinkage, no tuning, no alternative model.")
    lines.append("")
    lines.append("### Held-out RMSE comparison")
    lines.append("")
    lines.append("| Predictor | RMSE |")
    lines.append("| --- | ---: |")
    lines.append(f"| Global training-mean baseline | {ev['global_rmse']:.12f} |")
    lines.append(f"| Item-based collaborative filtering | {ev['item_rmse']:.12f} |")
    lines.append("")
    lines.append(f"- Absolute RMSE improvement (global - item-based): **{ev['absolute_improvement']:.12f}** ({ev['percent_improvement']:.6f}% relative to global baseline). Item-based below global mean: **{ev['item_rmse'] < ev['global_rmse']}**.")
    lines.append("- Interpretation: the matrix is very sparse (only 8.217290% of user-restaurant pairs observed), so most users rate few restaurants and collaborative signal is limited; still, positive item-item cosine neighbours from co-rated patterns provide person-specific signal beyond one global average, yielding a lower RMSE.")
    lines.append("")
    lines.append("### Final top-5 recommendations (refit on all ratings)")
    lines.append("")
    lines.append("- After evaluation, user means and item-item similarities were refit on ALL ratings in `interactions.csv`. Recommendations exclude every restaurant already rated by that user anywhere in the original dataset. Ranking: predicted rating rounded to 6 decimals descending, tie-broken by smaller `restaurant_id`.")
    lines.append("")
    for uid in TARGET_USERS:
        lines.append(f"#### User {uid}")
        lines.append("")
        lines.append("| Rank | Restaurant ID | Predicted rating (6 dp) |")
        lines.append("| ---: | ---: | ---: |")
        for rank, rec in enumerate(recs[uid], start=1):
            lines.append(f"| {rank} | {rec['restaurant_id']} | {rec['predicted_rating_rounded_6dp']:.6f} |")
        lines.append("")
    lines.append("### Reproducibility")
    lines.append("")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe scripts\partC_recommender.py")
    lines.append(r".\.venv\Scripts\python.exe tests\test_recommender.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def upsert_task5_section(report_path: Path, section: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not report_path.exists():
        raise FileNotFoundError(f"Report not found for Task 5 upsert: {report_path}")
    text = report_path.read_text(encoding="utf-8")
    if TASK5_HEADING in text:
        start = text.index(TASK5_HEADING)
        rest = text[start + len(TASK5_HEADING):]
        m = None
        for marker in ["\n## Task 6"]:
            idx = rest.find(marker)
            if idx != -1 and (m is None or idx < m):
                m = idx
        if m is None:
            text = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n"
        else:
            text = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n\n" + rest[m:].lstrip("\n")
    else:
        text = text.rstrip() + "\n\n" + section.rstrip() + "\n"
    report_path.write_text(text, encoding="utf-8")


def verify_report_task5(report_path: Path, payload: dict) -> None:
    text = report_path.read_text(encoding="utf-8")
    required = [
        "## Task 1 - Customer segmentation",
        "## Task 2 - Segment profiling and dimensionality reduction",
        "## Task 3 - Anomaly detection",
        "## Task 4 - Sensitivity and limits",
        TASK5_HEADING,
    ]
    missing = [m for m in required if m not in text]
    if missing:
        raise ValueError(f"Report missing Task 5 content: {missing}")
    for h in required:
        if text.count(h) != 1:
            raise ValueError(f"Heading appears not exactly once: {h}")
    idxs = [text.index(h) for h in required]
    if idxs != sorted(idxs):
        raise ValueError("Task headings out of order")
    ev = payload["eval"]
    for marker in [f"Global training-mean baseline | {ev['global_rmse']:.12f}", f"Item-based collaborative filtering | {ev['item_rmse']:.12f}"]:
        if marker not in text:
            raise ValueError(f"Missing RMSE marker: {marker}")
    for uid in TARGET_USERS:
        if f"#### User {uid}" not in text:
            raise ValueError(f"Missing user block: {uid}")
        for rec in payload["recommendations"][uid]:
            row = f"| {rec['restaurant_id']} | {rec['predicted_rating_rounded_6dp']:.6f} |"
            if row not in text:
                raise ValueError(f"Missing recommendation row for user {uid}: {row}")


def main() -> None:
    payload = run_task5()
    section = render_task5_report(payload)
    upsert_task5_section(REPORT_PATH, section)
    verify_report_task5(REPORT_PATH, payload)

    sp = payload["sparsity"]
    split = payload["split_info"]
    ev = payload["eval"]
    print(f"rows={payload['checks']['rows']} users={sp['n_users']} restaurants={sp['n_restaurants']} observed={sp['observed_ratings']} possible={sp['possible_interactions']} missing_entries={sp['missing_entries']} sparsity={sp['sparsity']:.12f} sparsity_pct={sp['sparsity_pct']:.6f}")
    print(f"train={split['n_train']} test={split['n_test']} test_fraction={split['test_fraction']:.12f} index_overlap={split['index_overlap']} index_union_equals_all={split['index_union_equals_all']}")
    print(f"global_rmse={ev['global_rmse']:.12f} item_rmse={ev['item_rmse']:.12f} improvement={ev['absolute_improvement']:.12f} improvement_pct={ev['percent_improvement']:.6f}")
    for uid in TARGET_USERS:
        recs = payload["recommendations"][uid]
        ids = [r["restaurant_id"] for r in recs]
        preds = [f"{r['predicted_rating_rounded_6dp']:.6f}" for r in recs]
        print(f"user={uid} ids={ids} preds={preds}")
    print("report_verification=PASSED")


if __name__ == "__main__":
    main()

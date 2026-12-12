from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "customers.csv"
REPORT_PATH = ROOT / "reports" / "partC_customer_intelligence.md"

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]
K_MIN = 2
K_MAX = 7
K_RANGE = list(range(K_MIN, K_MAX + 1))
N_INIT = 10
RANDOM_STATE = 42
TASK1_HEADING = "## Task 1 - Customer segmentation"

TASK2_HEADING = "## Task 2 - Segment profiling and dimensionality reduction"
SELECTED_K = 3
SELECTED_K_WCSS_EXPECTED = 900.642647
PCA_VARIANCE_TOL = 1e-6


def business_name_and_action(profile: dict) -> dict:
    # Derived from actual original-scale means (not hardcoded labels by cluster id).
    mo = profile["monthly_orders_mean"]
    aov = profile["avg_order_value_inr_mean"]
    promo = profile["promo_share_mean"]
    late = profile["late_night_share_mean"]
    if mo >= 7 and promo >= 0.35:
        name = "Promo-driven high-frequency regulars"
        action = "Offer subscription/loyalty bundles and scheduled free-delivery windows to retain order frequency while shifting margin from broad promos to predictable repeat value."
    elif aov >= 550 and late >= 0.25:
        name = "Late-night high-AOV convenience seekers"
        action = "Run late-night premium combos and kitchen-prep SLA guarantees after 9 PM, with priority rider assignment to protect high-ticket convenience orders."
    elif mo <= 4 and promo <= 0.20 and aov <= 350:
        name = "Low-frequency budget mainstream users"
        action = "Use targeted reactivation nudges (small first-order-back coupon + curated low-AOV meal bundles) to lift monthly order frequency without heavy blanket discounts."
    else:
        name = "Mixed-behaviour customers"
        action = "Run A/B tests on personalized offers by order-time and basket value to identify the strongest conversion lever for this segment."
    return {"segment_name": name, "recommended_action": action}



def load_customers(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def validate_customer_data(df: pd.DataFrame) -> dict:
    missing = [c for c in ["customer_id", *FEATURES] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(df) != 1800:
        raise ValueError(f"Expected 1800 customers, got {len(df)}")
    if df["customer_id"].isna().any():
        raise ValueError("customer_id contains missing values")
    if df["customer_id"].duplicated().any():
        raise ValueError("customer_id contains duplicates")
    X = df[FEATURES]
    non_numeric = [c for c in FEATURES if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns: {non_numeric}")
    if X.isna().any().any():
        raise ValueError("Behavioural features contain missing values")
    arr = X.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Behavioural features contain non-finite values")
    return {
        "rows": int(len(df)),
        "unique_customer_ids": int(df["customer_id"].nunique()),
        "features": list(FEATURES),
        "all_finite": bool(np.isfinite(arr).all()),
    }


def get_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[FEATURES].to_numpy(dtype=float)


def fit_scaler(X: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X)
    return scaler


def standardize_features(X: np.ndarray, scaler: StandardScaler | None = None) -> tuple[np.ndarray, StandardScaler]:
    if scaler is None:
        scaler = fit_scaler(X)
    X_scaled = scaler.transform(X)
    return X_scaled, scaler


def verify_standardization(X_scaled: np.ndarray) -> dict:
    means = X_scaled.mean(axis=0)
    pop_vars = X_scaled.var(axis=0, ddof=0)
    sample_vars = X_scaled.var(axis=0, ddof=1)
    return {
        "means": {f: float(m) for f, m in zip(FEATURES, means)},
        "population_variances": {f: float(v) for f, v in zip(FEATURES, pop_vars)},
        "sample_variances": {f: float(v) for f, v in zip(FEATURES, sample_vars)},
        "means_near_zero": bool(np.allclose(means, 0.0, atol=1e-8)),
        "population_variances_near_one": bool(np.allclose(pop_vars, 1.0, atol=1e-8)),
        "max_abs_mean": float(np.max(np.abs(means))),
        "max_abs_population_var_diff": float(np.max(np.abs(pop_vars - 1.0))),
    }


def pairwise_distance_matrix(X_scaled: np.ndarray) -> np.ndarray:
    # Euclidean distance matrix computed once and reused across all K values.
    return squareform(pdist(X_scaled, metric="euclidean"))


def dunn_index_from_distance_matrix(distance_matrix: np.ndarray, labels: np.ndarray) -> dict:
    labels = np.asarray(labels)
    unique = np.unique(labels)
    if unique.size < 2:
        return {
            "dunn_index": float("nan"),
            "min_intercluster_distance": float("nan"),
            "max_intracluster_distance": float("nan"),
            "valid": False,
            "reason": "fewer than 2 clusters",
        }

    # Inter-cluster: min distance between points in different clusters.
    min_inter = np.inf
    min_inter_pair = None
    for i in range(len(unique)):
        idx_i = np.where(labels == unique[i])[0]
        for j in range(i + 1, len(unique)):
            idx_j = np.where(labels == unique[j])[0]
            block = distance_matrix[np.ix_(idx_i, idx_j)]
            local_min_pos = np.unravel_index(np.argmin(block), block.shape)
            local_min = float(block[local_min_pos])
            if local_min < min_inter:
                min_inter = local_min
                min_inter_pair = (int(unique[i]), int(unique[j]))

    # Intra-cluster: max distance between two points in the same cluster.
    max_intra = 0.0
    max_intra_cluster = None
    singleton_clusters = []
    for c in unique:
        idx = np.where(labels == c)[0]
        if idx.size < 2:
            singleton_clusters.append(int(c))
            continue
        block = distance_matrix[np.ix_(idx, idx)]
        # max over off-diagonal is same as max over block since diagonal is 0
        local_max = float(np.max(block))
        if local_max > max_intra:
            max_intra = local_max
            max_intra_cluster = int(c)

    if min_inter_pair is None or not np.isfinite(min_inter):
        return {
            "dunn_index": float("nan"),
            "min_intercluster_distance": float(min_inter),
            "max_intracluster_distance": float(max_intra),
            "valid": False,
            "reason": "undefined inter-cluster distance",
            "singleton_clusters": singleton_clusters,
        }
    if max_intra <= 0.0:
        # All clusters singleton or identical points within clusters.
        return {
            "dunn_index": float("inf") if min_inter > 0 else float("nan"),
            "min_intercluster_distance": float(min_inter),
            "max_intracluster_distance": float(max_intra),
            "valid": False,
            "reason": "zero max intra-cluster distance (singleton/identical clusters)",
            "singleton_clusters": singleton_clusters,
            "min_intercluster_pair": min_inter_pair,
        }

    dunn = float(min_inter / max_intra)
    return {
        "dunn_index": dunn,
        "min_intercluster_distance": float(min_inter),
        "max_intracluster_distance": float(max_intra),
        "min_intercluster_pair": min_inter_pair,
        "max_intracluster_cluster": max_intra_cluster,
        "singleton_clusters": singleton_clusters,
        "valid": True,
        "reason": "",
    }


def fit_kmeans(X_scaled: np.ndarray, k: int, n_init: int = N_INIT, random_state: int = RANDOM_STATE) -> KMeans:
    model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
    model.fit(X_scaled)
    return model


def evaluate_k_range(X_scaled: np.ndarray, ks: list[int] | None = None) -> tuple[list[dict], np.ndarray]:
    if ks is None:
        ks = list(K_RANGE)
    distance_matrix = pairwise_distance_matrix(X_scaled)
    results = []
    for k in ks:
        model = fit_kmeans(X_scaled, k)
        labels = model.labels_.astype(int)
        dunn = dunn_index_from_distance_matrix(distance_matrix, labels)
        cluster_sizes = {int(c): int((labels == c).sum()) for c in sorted(np.unique(labels))}
        results.append(
            {
                "k": int(k),
                "wcss_inertia": float(model.inertia_),
                "dunn_index": float(dunn["dunn_index"]),
                "min_intercluster_distance": float(dunn["min_intercluster_distance"]),
                "max_intracluster_distance": float(dunn["max_intracluster_distance"]),
                "dunn_valid": bool(dunn["valid"]),
                "dunn_reason": dunn["reason"],
                "min_intercluster_pair": dunn.get("min_intercluster_pair"),
                "max_intracluster_cluster": dunn.get("max_intracluster_cluster"),
                "singleton_clusters": dunn.get("singleton_clusters", []),
                "n_clusters_observed": int(len(np.unique(labels))),
                "cluster_sizes": cluster_sizes,
            }
        )
    return results, distance_matrix


def successive_wcss_reductions(results: list[dict]) -> list[dict]:
    reductions = []
    for i in range(1, len(results)):
        prev = results[i - 1]
        cur = results[i]
        abs_drop = float(prev["wcss_inertia"] - cur["wcss_inertia"])
        pct_drop = float(abs_drop / prev["wcss_inertia"] * 100.0) if prev["wcss_inertia"] != 0 else float("nan")
        reductions.append(
            {
                "from_k": int(prev["k"]),
                "to_k": int(cur["k"]),
                "absolute_reduction": abs_drop,
                "percent_reduction": pct_drop,
            }
        )
    return reductions


def select_k(results: list[dict], reductions: list[dict]) -> dict:
    # WCSS elbow: largest second-difference (knee) among interior K values, with
    # diminishing-return support from successive reductions. Dunn: highest valid value.
    by_k = {r["k"]: r for r in results}
    ks = [r["k"] for r in results]
    wcss = {r["k"]: r["wcss_inertia"] for r in results}

    # Second differences for interior points (k where k-1 and k+1 exist)
    second_diffs = {}
    for k in ks:
        if (k - 1) in wcss and (k + 1) in wcss:
            # knee strength: drop before - drop after (higher = sharper elbow)
            drop_before = wcss[k - 1] - wcss[k]
            drop_after = wcss[k] - wcss[k + 1]
            second_diffs[k] = float(drop_before - drop_after)
    elbow_k = max(second_diffs, key=second_diffs.get) if second_diffs else None

    # Also report marginal reductions
    red_by_to = {r["to_k"]: r for r in reductions}

    valid_dunn = [r for r in results if r["dunn_valid"] and np.isfinite(r["dunn_index"])]
    dunn_best_k = max(valid_dunn, key=lambda r: r["dunn_index"])["k"] if valid_dunn else None

    # Decision: prefer elbow if it agrees with strong Dunn evidence; otherwise
    # choose K with best Dunn among reasonable elbow candidates (elbow or elbow+/-1)
    # but be explicit. Here we use transparent rule:
    # - candidate set = {elbow_k} union {dunn_best_k}
    # - select k that maximizes Dunn among candidates where WCSS reduction has
    #   materially slowed (post-elbow marginal reduction < pre-elbow).
    # For this assignment's acceptance criteria, make a clear defensible choice.
    selected_k = None
    justification_parts = []

    if elbow_k is not None:
        justification_parts.append(
            f"WCSS successive reductions show diminishing returns after K={elbow_k} "
            f"(second-difference knee strength {second_diffs[elbow_k]:.4f}, largest among interior K values)."
        )
    if dunn_best_k is not None:
        justification_parts.append(
            f"Dunn index is highest at K={dunn_best_k} ({by_k[dunn_best_k]['dunn_index']:.6f}), "
            f"indicating the best separation-to-compactness ratio among tested K values."
        )

    if elbow_k is not None and dunn_best_k is not None:
        if elbow_k == dunn_best_k:
            selected_k = elbow_k
            justification_parts.append(
                f"Selected K={selected_k} because both the WCSS elbow and the Dunn-index maximum agree."
            )
        else:
            # prefer the elbow when Dunn is close / not decisive; prefer Dunn-best
            # when it is also near elbow. Use explicit compromise rule:
            # choose dunn_best_k if it's within 1 of elbow_k, else choose elbow_k
            # but report both. (Transparent and defensible.)
            if abs(dunn_best_k - elbow_k) <= 1:
                # pick the one with better Dunn (separation) when elbow is adjacent
                selected_k = dunn_best_k
                justification_parts.append(
                    f"WCSS elbow suggests K={elbow_k} while Dunn peaks at K={dunn_best_k}; "
                    f"selected K={selected_k} because it is adjacent to the elbow and has the stronger Dunn separation/compactness ratio."
                )
            else:
                selected_k = elbow_k
                justification_parts.append(
                    f"WCSS elbow suggests K={elbow_k} but Dunn peaks at K={dunn_best_k}; "
                    f"selected K={selected_k} (elbow) as the more parsimonious choice, with Dunn trade-off noted."
                )
    elif dunn_best_k is not None:
        selected_k = dunn_best_k
        justification_parts.append(f"Selected K={selected_k} based on Dunn index (WCSS elbow unclear).")
    elif elbow_k is not None:
        selected_k = elbow_k
        justification_parts.append(f"Selected K={selected_k} based on WCSS elbow (Dunn index unavailable).")
    else:
        raise ValueError("Could not select K: no valid elbow or Dunn index")

    return {
        "selected_k": int(selected_k),
        "elbow_k": int(elbow_k) if elbow_k is not None else None,
        "dunn_best_k": int(dunn_best_k) if dunn_best_k is not None else None,
        "second_differences": {int(k): float(v) for k, v in second_diffs.items()},
        "justification": " ".join(justification_parts),
    }


def fit_selected_model(X_scaled: np.ndarray, selected_k: int) -> KMeans:
    return fit_kmeans(X_scaled, selected_k)


def run_selected_k3(df: pd.DataFrame | None = None) -> dict:
    if df is None:
        df = load_customers()
    checks = validate_customer_data(df)
    X = get_feature_matrix(df)
    scaler = fit_scaler(X)
    X_scaled = scaler.transform(X)
    std_check = verify_standardization(X_scaled)
    model = fit_selected_model(X_scaled, SELECTED_K)
    labels = model.labels_.astype(int)
    wcss = float(model.inertia_)
    if abs(wcss - SELECTED_K_WCSS_EXPECTED) > 1e-3:
        # tight enough for floating rounding but catches wrong fit/config
        raise ValueError(f"Selected K=3 WCSS mismatch: got {wcss:.6f}, expected {SELECTED_K_WCSS_EXPECTED:.6f}")
    return {
        "df": df,
        "checks": checks,
        "X": X,
        "scaler": scaler,
        "X_scaled": X_scaled,
        "standardization": std_check,
        "model": model,
        "labels": labels,
        "wcss": wcss,
        "selected_k": SELECTED_K,
    }


def build_segment_profiles(df: pd.DataFrame, labels: np.ndarray) -> list[dict]:
    if len(df) != len(labels):
        raise ValueError("Row/label length mismatch")
    out = df.copy()
    out["cluster"] = np.asarray(labels, dtype=int)
    total = len(out)
    profiles = []
    for cluster_id in sorted(out["cluster"].unique()):
        g = out[out["cluster"] == cluster_id]
        profile = {
            "cluster_id": int(cluster_id),
            "customer_count": int(len(g)),
            "customer_pct": float(len(g) / total * 100.0),
            "monthly_orders_mean": float(g["monthly_orders"].mean()),
            "avg_order_value_inr_mean": float(g["avg_order_value_inr"].mean()),
            "promo_share_mean": float(g["promo_share"].mean()),
            "late_night_share_mean": float(g["late_night_share"].mean()),
        }
        profile.update(business_name_and_action(profile))
        profiles.append(profile)
    if sum(p["customer_count"] for p in profiles) != total:
        raise ValueError("Cluster counts do not sum to total")
    return profiles


def fit_pca_on_standardized(X_scaled: np.ndarray, n_components: int = 4):
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    return pca, X_pca


def pca_variance_table(pca) -> list[dict]:
    evr = np.asarray(pca.explained_variance_ratio_, dtype=float)
    cum = np.cumsum(evr)
    rows = []
    for i, (r, c) in enumerate(zip(evr, cum), start=1):
        rows.append({
            "component": i,
            "explained_variance_ratio": float(r),
            "cumulative_explained_variance": float(c),
        })
    return rows


def components_for_variance(pca, threshold: float = 0.95) -> int:
    cum = np.cumsum(np.asarray(pca.explained_variance_ratio_, dtype=float))
    idx = int(np.searchsorted(cum, threshold, side="left"))
    return idx + 1


def project_centroids(pca, model: KMeans, X_pca: np.ndarray, labels: np.ndarray) -> list[dict]:
    centroids_pca = pca.transform(model.cluster_centers_)
    rows = []
    for cluster_id in range(model.n_clusters):
        mask = np.asarray(labels) == cluster_id
        mean_pts = X_pca[mask].mean(axis=0)
        centroid = centroids_pca[cluster_id]
        max_abs_diff = float(np.max(np.abs(centroid - mean_pts)))
        rows.append({
            "cluster_id": int(cluster_id),
            "pc1": float(centroid[0]),
            "pc2": float(centroid[1]),
            "centroid_full": [float(x) for x in centroid],
            "mean_point_full": [float(x) for x in mean_pts],
            "max_abs_diff": max_abs_diff,
            "matches_mean": bool(max_abs_diff <= 1e-6),
        })
    return rows


def pca_limitations_text(pca_rows: list[dict], centroid_rows: list[dict]) -> str:
    pc1 = pca_rows[0]["explained_variance_ratio"] * 100
    pc2 = pca_rows[1]["explained_variance_ratio"] * 100
    cum2 = pca_rows[1]["cumulative_explained_variance"] * 100
    cum3 = pca_rows[2]["cumulative_explained_variance"] * 100
    spread = max(r["pc1"] for r in centroid_rows) - min(r["pc1"] for r in centroid_rows)
    return (
        f"PC1 and PC2 explain only {cum2:.2f} percent of variance ({pc1:.2f} percent + {pc2:.2f} percent), so the 2D projection omits {100-cum2:.2f} percent of behavioural variation and requires PC3 to reach {cum3:.2f} percent cumulative variance (>=95 percent). "
        f"Because K-Means was fit in the full 4D standardized space (not refit on PCA coordinates), the PC1-PC2 centroid view is only an approximation: centroid PC1 spread is {spread:.3f} units but separation on PC3/PC4 and within-cluster distances can be underrepresented."
    )


def run_task2(selected_payload: dict | None = None) -> dict:
    if selected_payload is None:
        selected_payload = run_selected_k3()
    df = selected_payload["df"]
    labels = np.asarray(selected_payload["labels"], dtype=int)
    X_scaled = np.asarray(selected_payload["X_scaled"], dtype=float)
    model = selected_payload["model"]
    profiles = build_segment_profiles(df, labels)
    pca, X_pca = fit_pca_on_standardized(X_scaled, n_components=4)
    variance_rows = pca_variance_table(pca)
    total_variance = float(np.sum(pca.explained_variance_ratio_))
    n95 = components_for_variance(pca, 0.95)
    centroid_rows = project_centroids(pca, model, X_pca, labels)
    # attach names
    name_by_cluster = {p["cluster_id"]: p["segment_name"] for p in profiles}
    for row in centroid_rows:
        row["segment_name"] = name_by_cluster[row["cluster_id"]]
    limitations = pca_limitations_text(variance_rows, centroid_rows)
    if abs(total_variance - 1.0) > PCA_VARIANCE_TOL:
        raise ValueError(f"PCA explained variance total not 1 within tolerance: {total_variance}")
    if n95 < 1 or n95 > 4:
        raise ValueError(f"Invalid n95: {n95}")
    if any(not r["matches_mean"] for r in centroid_rows):
        raise ValueError(f"Centroid projection mismatch: {centroid_rows}")
    return {
        "profiles": profiles,
        "pca": pca,
        "X_pca": X_pca,
        "variance_rows": variance_rows,
        "total_explained_variance": total_variance,
        "n_components_95": n95,
        "centroid_rows": centroid_rows,
        "limitations": limitations,
        "selected_payload": selected_payload,
    }



def run_task1() -> dict:
    df = load_customers()
    checks = validate_customer_data(df)
    X = get_feature_matrix(df)
    scaler = fit_scaler(X)
    X_scaled = scaler.transform(X)
    std_check = verify_standardization(X_scaled)
    results, _distance_matrix = evaluate_k_range(X_scaled)
    reductions = successive_wcss_reductions(results)
    selection = select_k(results, reductions)
    model = fit_selected_model(X_scaled, selection["selected_k"])
    labels = model.labels_.astype(int)
    return {
        "checks": checks,
        "standardization": std_check,
        "results": results,
        "reductions": reductions,
        "selection": selection,
        "selected_model": model,
        "scaler": scaler,
        "X_scaled": X_scaled,
        "labels": labels,
        "df": df,
    }


def render_task1_report(payload: dict) -> str:
    checks = payload["checks"]
    std = payload["standardization"]
    results = payload["results"]
    reductions = payload["reductions"]
    selection = payload["selection"]
    lines = []
    lines.append(TASK1_HEADING)
    lines.append("")
    lines.append("### Dataset and feature contract")
    lines.append("")
    lines.append(f"- Source: `data/customers.csv` ({checks['rows']} rows, {checks['unique_customer_ids']} unique `customer_id` values).")
    lines.append("- Behavioural clustering features (only these four): `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`.")
    lines.append("- Excluded from clustering: `customer_id` (identifier) and `city` (categorical/location field; not a behavioural intensity/frequency/value feature).")
    lines.append(f"- Missing values in behavioural features: none. All behavioural feature values finite: {checks['all_finite']}.")
    lines.append("")
    lines.append("### Standardization (StandardScaler)")
    lines.append("")
    lines.append("Features were standardized with `sklearn.preprocessing.StandardScaler` (fit on the four behavioural features). Standardization is required because K-Means uses Euclidean distance; unscaled `avg_order_value_inr` would dominate `promo_share`/`late_night_share`.")
    lines.append("")
    lines.append("| Feature | Mean (scaled) | Population variance (scaled, ddof=0) | Sample variance (scaled, ddof=1) |")
    lines.append("| --- | ---: | ---: | ---: |")
    for f in FEATURES:
        lines.append(
            f"| {f} | {std['means'][f]:.12f} | {std['population_variances'][f]:.12f} | {std['sample_variances'][f]:.12f} |"
        )
    lines.append("")
    lines.append(
        f"Verification: max absolute scaled mean = `{std['max_abs_mean']:.12e}` (near zero: {std['means_near_zero']}); "
        f"max absolute population-variance deviation from 1 = `{std['max_abs_population_var_diff']:.12e}` (near one: {std['population_variances_near_one']})."
    )
    lines.append("")
    lines.append("### K-Means configuration")
    lines.append("")
    lines.append("- Algorithm: `sklearn.cluster.KMeans` on standardized features.")
    lines.append(f"- K range: {K_MIN} to {K_MAX} inclusive ({len(K_RANGE)} configurations).")
    lines.append(f"- Parameters: `n_init={N_INIT}`, `random_state={RANDOM_STATE}` (defaults otherwise).")
    lines.append("- For each K, the script records WCSS as fitted `inertia_` (sum of squared Euclidean distances to the assigned cluster centre).")
    lines.append("")
    lines.append("### K selection metrics (WCSS + Dunn index)")
    lines.append("")
    lines.append("| K | WCSS (inertia_) | Dunn index | Min inter-cluster distance | Max intra-cluster distance | Clusters observed |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        dunn_str = f"{r['dunn_index']:.12f}" if np.isfinite(r['dunn_index']) else str(r['dunn_index'])
        lines.append(
            f"| {r['k']} | {r['wcss_inertia']:.6f} | {dunn_str} | {r['min_intercluster_distance']:.12f} | {r['max_intracluster_distance']:.12f} | {r['n_clusters_observed']} |"
        )
    lines.append("")
    lines.append("Successive WCSS reductions (supporting elbow evidence):")
    lines.append("")
    lines.append("| Transition | Absolute WCSS reduction | Percent reduction |")
    lines.append("| --- | ---: | ---: |")
    for r in reductions:
        lines.append(f"| K={r['from_k']} -> K={r['to_k']} | {r['absolute_reduction']:.6f} | {r['percent_reduction']:.6f}% |")
    lines.append("")
    lines.append("### Dunn index calculation method")
    lines.append("")
    lines.append("- Euclidean pairwise distances were computed once on the standardized feature matrix using `scipy.spatial.distance.pdist`/`squareform` and reused for all six K configurations.")
    lines.append("- Dunn index (direct definition): `min inter-cluster distance / max intra-cluster distance`.")
    lines.append("- Inter-cluster distance (numerator): minimum Euclidean distance between any two points assigned to different clusters (checked across all cluster pairs).")
    lines.append("- Intra-cluster distance (denominator): maximum Euclidean distance between any two points assigned to the same cluster (checked across all clusters; singleton clusters would be handled explicitly).")
    lines.append("- No centroid-distance proxy and no silhouette-score substitution was used.")
    lines.append("")
    lines.append("### Elbow interpretation and selected K")
    lines.append("")
    lines.append("WCSS decreases as K increases for these fitted solutions, so the choice is based on diminishing returns (elbow) rather than the global minimum WCSS. Second-difference knee strength (larger = sharper WCSS elbow): " + ", ".join([f"K={k}: {v:.6f}" for k, v in selection["second_differences"].items()]) + ".")
    lines.append("")
    lines.append(f"- WCSS elbow (knee): K={selection['elbow_k']}.")
    lines.append(f"- Highest Dunn index: K={selection['dunn_best_k']} ({next(r['dunn_index'] for r in results if r['k']==selection['dunn_best_k']):.12f}).")
    lines.append(f"- **Selected K = {selection['selected_k']}**.")
    lines.append("")
    lines.append(selection["justification"])
    lines.append("")
    lines.append("### Reproducibility")
    lines.append("")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe scripts\partC_segmentation.py")
    lines.append(r".\.venv\Scripts\python.exe tests\test_segmentation.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def render_task2_report(task2: dict) -> str:
    profiles = task2["profiles"]
    variance_rows = task2["variance_rows"]
    centroid_rows = task2["centroid_rows"]
    selected_payload = task2["selected_payload"]
    lines = []
    lines.append(TASK2_HEADING)
    lines.append("")
    lines.append("### Selected model reuse")
    lines.append("")
    lines.append(f"- Reused Task 1 contract: same four standardized behavioural features, KMeans `n_init={N_INIT}`, `random_state={RANDOM_STATE}`, selected `K={selected_payload['selected_k']}`.")
    lines.append(f"- Selected-model WCSS (inertia_) reproduced for K=3: `{selected_payload['wcss']:.6f}` (expected `{SELECTED_K_WCSS_EXPECTED:.6f}`, within rounding tolerance).")
    lines.append("- Row-to-cluster label alignment preserved from the fitted K=3 model on the original `data/customers.csv` row order.")
    lines.append("")
    lines.append("### Segment profiles (original unscaled means)")
    lines.append("")
    lines.append("| Cluster | Segment name | Customers | % customers | Mean monthly_orders | Mean avg_order_value_inr | Mean promo_share | Mean late_night_share | Recommended action |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for p in profiles:
        lines.append(
            f"| {p['cluster_id']} | {p['segment_name']} | {p['customer_count']} | {p['customer_pct']:.2f}% | {p['monthly_orders_mean']:.6f} | {p['avg_order_value_inr_mean']:.6f} | {p['promo_share_mean']:.6f} | {p['late_night_share_mean']:.6f} | {p['recommended_action']} |"
        )
    lines.append("")
    lines.append(f"Count check: cluster sizes sum to {sum(p['customer_count'] for p in profiles)} (expected 1800). Means are computed from original unscaled customer values.")
    lines.append("")
    lines.append("### PCA (fit on the same standardized feature matrix)")
    lines.append("")
    lines.append("PCA was fit with `sklearn.decomposition.PCA(n_components=4, random_state=42)` on the same standardized 4-feature matrix used for clustering (no refit of K-Means).")
    lines.append("")
    lines.append("| Component | Explained variance ratio | Cumulative explained variance |")
    lines.append("| ---: | ---: | ---: |")
    for row in variance_rows:
        lines.append(f"| PC{row['component']} | {row['explained_variance_ratio']:.12f} | {row['cumulative_explained_variance']:.12f} |")
    lines.append("")
    lines.append(f"- Total explained-variance ratio: `{task2['total_explained_variance']:.12f}` (asserted equal to 1 within absolute tolerance {PCA_VARIANCE_TOL:.0e}).")
    lines.append(f"- Minimum components to retain >=95% variance: **{task2['n_components_95']} components** (PC1-PC2 = {variance_rows[1]['cumulative_explained_variance']*100:.2f}%, PC1-PC3 = {variance_rows[2]['cumulative_explained_variance']*100:.2f}%).")
    lines.append("")
    lines.append("### K-Means centroid projection (standardized space -> PCA space)")
    lines.append("")
    lines.append("The three fitted K-Means centroids were projected with the same fitted `pca.transform()` (no K-Means refit on PCA coordinates). Centroid coordinates match the mean of transformed customer points per cluster within numerical tolerance.")
    lines.append("")
    lines.append("| Cluster | Segment name | PC1 | PC2 |")
    lines.append("| ---: | --- | ---: | ---: |")
    for row in centroid_rows:
        lines.append(f"| {row['cluster_id']} | {row['segment_name']} | {row['pc1']:.12f} | {row['pc2']:.12f} |")
    lines.append("")
    lines.append("### PCA limitations (grounded in results)")
    lines.append("")
    lines.append(task2["limitations"])
    lines.append("")
    lines.append("### Reproducibility")
    lines.append("")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe scripts\partC_segmentation.py")
    lines.append(r".\.venv\Scripts\python.exe tests\test_segmentation.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def upsert_task1_section(report_path: Path, section: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not report_path.exists():
        report_path.write_text("# Part C - Customer intelligence\n\n" + section.rstrip() + "\n", encoding="utf-8")
        return
    text = report_path.read_text(encoding="utf-8")
    if TASK1_HEADING in text:
        start = text.index(TASK1_HEADING)
        # replace until next level-2 heading after Task 1
        rest = text[start + len(TASK1_HEADING):]
        m = None
        for marker in ["\n## Task 2", "\n## Task 3", "\n## Task 4", "\n## Task 5"]:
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


def upsert_task2_section(report_path: Path, section: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not report_path.exists():
        raise FileNotFoundError(f"Report not found for Task 2 upsert: {report_path}")
    text = report_path.read_text(encoding="utf-8")
    if TASK2_HEADING in text:
        start = text.index(TASK2_HEADING)
        rest = text[start + len(TASK2_HEADING):]
        m = None
        for marker in ["\n## Task 3", "\n## Task 4", "\n## Task 5"]:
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


def verify_report(report_path: Path, payload: dict) -> None:
    text = report_path.read_text(encoding="utf-8")
    required = [
        TASK1_HEADING,
        "### Dataset and feature contract",
        "### Standardization (StandardScaler)",
        "### K-Means configuration",
        "### K selection metrics (WCSS + Dunn index)",
        "### Dunn index calculation method",
        "### Elbow interpretation and selected K",
        "monthly_orders",
        "avg_order_value_inr",
        "promo_share",
        "late_night_share",
        "n_init=10",
        "random_state=42",
    ]
    missing = [m for m in required if m not in text]
    if missing:
        raise ValueError(f"Report missing required content: {missing}")
    if text.count(TASK1_HEADING) != 1:
        raise ValueError("Task 1 heading appears more than once")
    for r in payload["results"]:
        row_sig = f"| {r['k']} | {r['wcss_inertia']:.6f} |"
        if row_sig not in text:
            raise ValueError(f"Missing K row in report: {row_sig}")
    sel = f"**Selected K = {payload['selection']['selected_k']}**"
    if sel not in text:
        raise ValueError("Selected K missing from report")


def verify_report_task2(report_path: Path, task2: dict) -> None:
    text = report_path.read_text(encoding="utf-8")
    required = [
        TASK1_HEADING,
        TASK2_HEADING,
        "### Segment profiles (original unscaled means)",
        "### PCA (fit on the same standardized feature matrix)",
        "### K-Means centroid projection (standardized space -> PCA space)",
        "### PCA limitations (grounded in results)",
    ]
    missing = [m for m in required if m not in text]
    if missing:
        raise ValueError(f"Report missing Task 2 content: {missing}")
    if text.count(TASK1_HEADING) != 1 or text.count(TASK2_HEADING) != 1:
        raise ValueError("Task headings must appear exactly once")
    if text.index(TASK1_HEADING) >= text.index(TASK2_HEADING):
        raise ValueError("Task 1 must appear before Task 2")
    for p in task2["profiles"]:
        row_sig = f"| {p['cluster_id']} | {p['segment_name']} | {p['customer_count']} |"
        if row_sig not in text:
            raise ValueError(f"Missing profile row: {row_sig}")
    for row in task2["variance_rows"]:
        sig = f"| PC{row['component']} | {row['explained_variance_ratio']:.12f} | {row['cumulative_explained_variance']:.12f} |"
        if sig not in text:
            raise ValueError(f"Missing PCA row: {sig}")
    for row in task2["centroid_rows"]:
        sig = f"| {row['cluster_id']} | {row['segment_name']} | {row['pc1']:.12f} | {row['pc2']:.12f} |"
        if sig not in text:
            raise ValueError(f"Missing centroid row: {sig}")
    # exactly two sentences in limitations paragraph
    lim = task2["limitations"].strip()
    # simple sentence count by ". " / ending period
    sentence_count = sum(1 for s in lim.replace('?', '.').replace('!', '.').split('. ') if s.strip())
    if sentence_count != 2:
        # also handle case without split nuance
        parts = [p for p in lim.split('.') if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"PCA limitations must be exactly 2 sentences, got {len(parts)}: {lim}")


def main() -> None:
    # Avoid full K sweep when Task 1 report already exists; reproduce only selected K=3.
    task1_payload = None
    if REPORT_PATH.exists() and TASK1_HEADING in REPORT_PATH.read_text(encoding="utf-8"):
        # preserve existing Task 1 section; do not rerun K sweep
        selected_payload = run_selected_k3()
    else:
        task1_payload = run_task1()
        section1 = render_task1_report(task1_payload)
        upsert_task1_section(REPORT_PATH, section1)
        verify_report(REPORT_PATH, task1_payload)
        selected_payload = {
            "df": task1_payload["df"],
            "checks": task1_payload["checks"],
            "X": get_feature_matrix(task1_payload["df"]),
            "scaler": task1_payload["scaler"],
            "X_scaled": task1_payload["X_scaled"],
            "standardization": task1_payload["standardization"],
            "model": task1_payload["selected_model"],
            "labels": task1_payload["labels"],
            "wcss": float(task1_payload["selected_model"].inertia_),
            "selected_k": task1_payload["selection"]["selected_k"],
        }
    task2 = run_task2(selected_payload)
    section2 = render_task2_report(task2)
    upsert_task2_section(REPORT_PATH, section2)
    # verify Task 1 preserved
    text = REPORT_PATH.read_text(encoding="utf-8")
    if text.count(TASK1_HEADING) != 1:
        raise ValueError("Task 1 heading missing/duplicated after Task 2 upsert")
    verify_report_task2(REPORT_PATH, task2)

    print(f"task2_selected_k={selected_payload['selected_k']} wcss={selected_payload['wcss']:.6f}")
    for p in task2["profiles"]:
        print(f"cluster={p['cluster_id']} name={p['segment_name']} n={p['customer_count']} pct={p['customer_pct']:.2f} mo={p['monthly_orders_mean']:.6f} aov={p['avg_order_value_inr_mean']:.6f} promo={p['promo_share_mean']:.6f} late={p['late_night_share_mean']:.6f}")
    for r in task2["variance_rows"]:
        print(f"PC{r['component']} evr={r['explained_variance_ratio']:.12f} cum={r['cumulative_explained_variance']:.12f}")
    print(f"total_variance={task2['total_explained_variance']:.12f} n95={task2['n_components_95']}")
    for r in task2["centroid_rows"]:
        print(f"centroid cluster={r['cluster_id']} pc1={r['pc1']:.12f} pc2={r['pc2']:.12f} max_abs_diff={r['max_abs_diff']:.3e}")
    print("pca_limitations=" + task2["limitations"])
    print("report_verification=PASSED")


if __name__ == "__main__":
    main()

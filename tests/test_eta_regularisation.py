"""
Focused checks for Part B Stage 1 task 4 (Ridge, Lasso, ElasticNet).

Run with the project virtual environment:

    .venv\\Scripts\\python.exe tests\\test_eta_regularisation.py

Functions are named ``test_*`` so pytest can collect them later; ``main`` runs
the assertions directly with no third-party test dependency.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from features import NUMERIC_FEATURES, build_features  # noqa: E402

import partB_eta_regularisation as reg  # noqa: E402

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
SMALL_TRAIN = pd.read_csv(TRAIN_PATH).head(300).reset_index(drop=True)


def _freq_counts(frame: pd.DataFrame) -> dict:
    return frame["restaurant_id"].value_counts().to_dict()


def test_grid_and_cv_configuration() -> None:
    np.testing.assert_allclose(reg.ALPHA_GRID, np.logspace(-4, 2, 10))
    assert reg.ALPHA_GRID.size == 10
    assert reg.L1_RATIOS == [0.1, 0.5, 0.9]
    assert reg.CV_FOLDS == 5
    assert reg.SCORING == "neg_root_mean_squared_error"

    cv = reg.make_cv()
    assert isinstance(cv, KFold)
    assert cv.n_splits == 5
    assert cv.shuffle is True
    assert cv.random_state == 42


def test_model_specifications_cover_required_grids() -> None:
    specs = reg.model_specifications()
    assert set(specs) == {"Ridge", "Lasso", "ElasticNet"}

    for name in ("Ridge", "Lasso"):
        estimator, grid = specs[name]
        np.testing.assert_allclose(grid["model__alpha"], reg.ALPHA_GRID)

    estimator, grid = specs["ElasticNet"]
    assert isinstance(estimator, ElasticNet)
    np.testing.assert_allclose(grid["model__alpha"], reg.ALPHA_GRID)
    assert grid["model__l1_ratio"] == [0.1, 0.5, 0.9]

    assert isinstance(specs["Ridge"][0], Ridge)
    assert isinstance(specs["Lasso"][0], Lasso)
    assert specs["Lasso"][0].max_iter >= 100_000
    assert specs["ElasticNet"][0].max_iter >= 100_000


def test_pipeline_structure_matches_assignment() -> None:
    pipeline = reg.make_regularised_pipeline(Lasso(), _freq_counts(SMALL_TRAIN))

    first_name, first_step = pipeline.steps[0]
    assert first_name == "features"
    assert isinstance(first_step, FunctionTransformer)
    assert first_step.kw_args["freq_counts"] == _freq_counts(SMALL_TRAIN)

    pipeline.fit(SMALL_TRAIN, SMALL_TRAIN[reg.TARGET])
    encoder = pipeline.named_steps["preprocess"].named_transformers_[
        "cat"
    ].named_steps["onehot"]
    assert isinstance(encoder, OneHotEncoder)
    assert encoder.get_params()["drop"] == "first"
    assert encoder.get_params()["handle_unknown"] == "ignore"


def test_regularised_pipelines_fit_and_predict() -> None:
    freq_counts = _freq_counts(SMALL_TRAIN)
    models = [
        Ridge(alpha=1.0),
        Lasso(alpha=0.01, max_iter=reg.MAX_ITER),
        ElasticNet(alpha=0.01, l1_ratio=0.9, max_iter=reg.MAX_ITER),
    ]
    for model in models:
        pipeline = reg.make_regularised_pipeline(model, freq_counts)
        pipeline.fit(SMALL_TRAIN, SMALL_TRAIN[reg.TARGET])
        predictions = pipeline.predict(SMALL_TRAIN.head(5))
        assert predictions.shape == (5,)
        assert np.isfinite(predictions).all()


def test_zero_coefficient_extraction() -> None:
    frame = pd.DataFrame(
        {
            "feature": ["num__a", "num__b", "cat__c_x", "cat__c_y"],
            "coefficient": [0.0, 1e-12, 0.5, -2.0],
        }
    )
    zeros = reg.zero_coefficients(frame)
    assert zeros["feature"].tolist() == ["num__a", "num__b"]


def test_grid_search_reports_and_extracts_lasso_zeros() -> None:
    freq_counts = _freq_counts(SMALL_TRAIN)
    search, caught = reg.run_grid_search(
        "Lasso",
        Lasso(max_iter=reg.MAX_ITER),
        {"model__alpha": [0.001, 0.01, 0.1]},
        SMALL_TRAIN,
        freq_counts,
        cv=reg.make_cv(),
    )

    assert np.isfinite(search.best_score_)
    assert search.best_score_ <= 0.0
    assert reg.convergence_warnings(caught) == []

    params, mean_rmse, std_rmse = reg.best_summary(search)
    np.testing.assert_allclose(mean_rmse, -search.best_score_)
    assert np.isfinite(std_rmse)
    assert set(params) == {"model__alpha"}

    coefficients = reg.coefficient_table(search)
    assert len(coefficients) == len(
        search.best_estimator_.named_steps["preprocess"].get_feature_names_out()
    )
    zeros = reg.zero_coefficients(coefficients)
    expected_zero_count = int(
        np.isclose(coefficients["coefficient"].to_numpy(), 0.0, atol=reg.ZERO_TOL).sum()
    )
    assert len(zeros) == expected_zero_count


def test_design_matrix_has_full_column_rank() -> None:
    freq_counts = _freq_counts(SMALL_TRAIN)
    search, _ = reg.run_grid_search(
        "Ridge",
        Ridge(),
        {"model__alpha": [1.0]},
        SMALL_TRAIN,
        freq_counts,
        cv=reg.make_cv(),
    )
    n_features, rank, expected = reg.design_matrix_rank(
        search.best_estimator_, SMALL_TRAIN
    )
    assert n_features == 32
    assert rank == expected == n_features + 1

    # The rank helper agrees with the assignment's direct computation.
    pipeline = search.best_estimator_
    features = pipeline.named_steps["features"].transform(SMALL_TRAIN)
    dense = pipeline.named_steps["preprocess"].transform(features)
    dense = dense.toarray() if hasattr(dense, "toarray") else np.asarray(dense)
    expected_rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(dense)), dense])))
    assert rank == expected_rank


def test_grid_search_is_reproducible() -> None:
    freq_counts = _freq_counts(SMALL_TRAIN)
    grid = {"model__alpha": [0.01, 0.1, 1.0]}

    search_a, _ = reg.run_grid_search("Ridge", Ridge(), grid, SMALL_TRAIN, freq_counts)
    search_b, _ = reg.run_grid_search("Ridge", Ridge(), grid, SMALL_TRAIN, freq_counts)

    assert search_a.best_params_ == search_b.best_params_
    np.testing.assert_allclose(
        search_a.best_estimator_.named_steps["model"].coef_,
        search_b.best_estimator_.named_steps["model"].coef_,
    )
    pd.testing.assert_frame_equal(
        reg.cv_results_frame(search_a, has_l1_ratio=False),
        reg.cv_results_frame(search_b, has_l1_ratio=False),
    )


def test_no_test_dataset_dependency() -> None:
    # Task 4 must select and evaluate on the training set only.
    assert reg.TRAIN_PATH.name == "train.csv"
    assert not hasattr(reg, "TEST_PATH")


def main() -> None:
    checks = [
        test_grid_and_cv_configuration,
        test_model_specifications_cover_required_grids,
        test_pipeline_structure_matches_assignment,
        test_regularised_pipelines_fit_and_predict,
        test_zero_coefficient_extraction,
        test_grid_search_reports_and_extracts_lasso_zeros,
        test_design_matrix_has_full_column_rank,
        test_grid_search_is_reproducible,
        test_no_test_dataset_dependency,
    ]
    for check in checks:
        check()
        print(f"PASS {check.__name__}")
    print(f"\nAll {len(checks)} Stage 1 task 4 regularisation checks passed.")


if __name__ == "__main__":
    main()

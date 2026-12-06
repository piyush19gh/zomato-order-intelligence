"""
Part B Stage 1 - task 4: regularisation (Ridge, Lasso, ElasticNet).

All three models reuse the Stage 1 feature engineering and preprocessing design:

* ``build_features`` is the first pipeline step, wrapped in the assignment-required
  ``FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})``.
  The frozen training restaurant-frequency dictionary travels inside the pipeline.
* Numeric features are median-imputed and standardised; categorical features are
  most-frequent-imputed and one-hot encoded with
  ``OneHotEncoder(drop="first", handle_unknown="ignore")`` (linear family, so the
  design matrix with an intercept has full column rank).

The penalty strength is chosen with ``GridSearchCV`` using a 5-fold shuffled
``KFold(random_state=42)`` and negative root mean squared error scoring. Only
``data/train.csv`` is read: the test set is never used for selection or
evaluation. No model artefact is written, so existing results are not overwritten.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from features import (  # noqa: E402
    make_feature_step,
    make_preprocessor,
    restaurant_frequency_counts,
)

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TARGET = "delivery_time_min"

ALPHA_GRID = np.logspace(-4, 2, 10)
L1_RATIOS = [0.1, 0.5, 0.9]
CV_FOLDS = 5
CV_RANDOM_STATE = 42
SCORING = "neg_root_mean_squared_error"
MAX_ITER = 100_000
ZERO_TOL = 1e-8


def make_cv() -> KFold:
    """The shared 5-fold shuffled splitter used for every grid search."""
    return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_RANDOM_STATE)


def make_regularised_pipeline(model: object, freq_counts: dict) -> Pipeline:
    """
    Build the full linear-family pipeline.

    ``build_features`` is the first step, wrapped as the assignment-required
    FunctionTransformer carrying the frozen training ``freq_counts`` in
    ``kw_args``. Preprocessing is the same ``drop="first"`` design used by the
    task 3 linear regression, so every model here sees an identical design matrix.
    """
    return Pipeline(
        steps=[
            ("features", make_feature_step(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=True)),
            ("model", model),
        ]
    )


def model_specifications() -> dict[str, tuple[object, dict]]:
    """Estimator and parameter grid for each regularised model."""
    return {
        "Ridge": (
            Ridge(),
            {"model__alpha": ALPHA_GRID},
        ),
        "Lasso": (
            Lasso(max_iter=MAX_ITER),
            {"model__alpha": ALPHA_GRID},
        ),
        "ElasticNet": (
            ElasticNet(max_iter=MAX_ITER),
            {"model__alpha": ALPHA_GRID, "model__l1_ratio": L1_RATIOS},
        ),
    }


def run_grid_search(
    name: str,
    estimator: object,
    param_grid: dict,
    train: pd.DataFrame,
    freq_counts: dict,
    cv: KFold | None = None,
) -> tuple[GridSearchCV, list[warnings.WarningMessage]]:
    """
    Run GridSearchCV on the training set and capture warnings.

    ``n_jobs=1`` keeps the run deterministic and lets convergence warnings raised
    inside each fold be captured reliably. The returned search is refitted on the
    full training set with the best hyperparameters.
    """
    pipeline = make_regularised_pipeline(estimator, freq_counts)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=SCORING,
        cv=make_cv() if cv is None else cv,
        refit=True,
        n_jobs=1,
        return_train_score=False,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(train, train[TARGET])

    if name:
        print(f"  fitted {name}: {len(search.cv_results_['params'])} candidates")
    return search, list(caught)


def convergence_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    """Return the messages of any ConvergenceWarning captured during a fit."""
    return [
        str(item.message)
        for item in caught
        if issubclass(item.category, ConvergenceWarning)
    ]


def cv_results_frame(search: GridSearchCV, has_l1_ratio: bool) -> pd.DataFrame:
    """Compact table of every grid candidate with RMSE in minutes."""
    results = pd.DataFrame(search.cv_results_)
    columns = ["param_model__alpha"]
    if has_l1_ratio:
        columns.append("param_model__l1_ratio")
    columns += ["mean_test_score", "std_test_score", "rank_test_score"]

    table = results[columns].copy()
    table["mean_cv_rmse"] = -table["mean_test_score"]
    table["std_cv_rmse"] = table["std_test_score"]
    table = table.drop(columns=["mean_test_score", "std_test_score"])
    table = table.sort_values("rank_test_score").reset_index(drop=True)
    return table


def best_summary(search: GridSearchCV) -> tuple[dict, float, float]:
    """Return best params, best mean CV RMSE and the fold standard deviation."""
    best_index = int(search.best_index_)
    results = search.cv_results_
    mean_rmse = float(-results["mean_test_score"][best_index])
    std_rmse = float(results["std_test_score"][best_index])
    return dict(search.best_params_), mean_rmse, std_rmse


def coefficient_table(search: GridSearchCV) -> pd.DataFrame:
    """Map the fitted model coefficients to their transformed feature names."""
    pipeline = search.best_estimator_
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    names = [str(name) for name in preprocessor.get_feature_names_out()]
    coefficients = np.asarray(model.coef_, dtype=float)
    return pd.DataFrame({"feature": names, "coefficient": coefficients})


def zero_coefficients(coefficients: pd.DataFrame) -> pd.DataFrame:
    """Rows whose coefficient Lasso set (numerically) to exactly zero."""
    mask = np.isclose(
        coefficients["coefficient"].to_numpy(dtype=float), 0.0, atol=ZERO_TOL
    )
    return coefficients.loc[mask].reset_index(drop=True)


def design_matrix_rank(pipeline: Pipeline, raw_frame: pd.DataFrame) -> tuple[int, int, int]:
    """
    Confirm the fitted linear-family design matrix has full column rank.

    Rebuilds the training design matrix with the fitted feature and preprocessing
    steps, prepends an intercept column, and compares the matrix rank with
    ``X.shape[1] + 1``. Returns ``(n_features, rank, expected_rank)``.
    """
    feature_step = pipeline.named_steps["features"]
    preprocessor = pipeline.named_steps["preprocess"]

    features = feature_step.transform(raw_frame)
    transformed = preprocessor.transform(features)
    dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)

    design = np.column_stack([np.ones(len(dense)), dense])
    rank = int(np.linalg.matrix_rank(design))
    expected_rank = int(dense.shape[1] + 1)
    return int(dense.shape[1]), rank, expected_rank


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    # Assignment-required: training-only frequency dictionary, computed once.
    freq_counts = restaurant_frequency_counts(train)

    print("Part B Stage 1 - task 4: regularisation")
    print(f"  training rows        : {len(train)}")
    print(f"  distinct restaurants : {len(freq_counts)}")
    print(f"  alpha grid           : {len(ALPHA_GRID)} values")
    print(f"  CV                   : {CV_FOLDS}-fold KFold(shuffle=True, random_state={CV_RANDOM_STATE})")
    print(f"  scoring              : {SCORING}")

    searches: dict[str, GridSearchCV] = {}
    caught_by_model: dict[str, list] = {}

    for name, (estimator, param_grid) in model_specifications().items():
        print(f"\n{name}")
        search, caught = run_grid_search(name, estimator, param_grid, train, freq_counts)
        searches[name] = search
        caught_by_model[name] = caught

        params, mean_rmse, std_rmse = best_summary(search)
        formatted = ", ".join(f"{key}={value}" for key, value in params.items())
        print(f"  best hyperparameters : {formatted}")
        print(f"  best CV RMSE         : {mean_rmse:.6f} minutes (fold std {std_rmse:.6f})")

        has_l1_ratio = name == "ElasticNet"
        table = cv_results_frame(search, has_l1_ratio=has_l1_ratio)
        print("  grid results (sorted by rank):")
        print(
            table.to_string(
                index=False,
                formatters={
                    "param_model__alpha": "{:.6g}".format,
                    "param_model__l1_ratio": "{:.1f}".format,
                    "mean_cv_rmse": "{:.6f}".format,
                    "std_cv_rmse": "{:.6f}".format,
                    "rank_test_score": "{:.0f}".format,
                },
            )
        )

        convergence = convergence_warnings(caught)
        if convergence:
            print(f"  convergence warnings : {len(convergence)}")
            for message in convergence[:3]:
                print(f"    {message}")
        else:
            print("  convergence warnings : none")

    lasso_search = searches["Lasso"]
    coefficients = coefficient_table(lasso_search)
    zeros = zero_coefficients(coefficients)
    print("\nLasso zero-valued coefficients")
    print(f"  total coefficients   : {len(coefficients)}")
    print(f"  zero coefficients    : {len(zeros)}")
    if len(zeros):
        for feature in zeros["feature"].tolist():
            print(f"    {feature}")
    else:
        print("    (none at the selected alpha)")

    print("\nFull-column-rank confirmation (fitted design matrix + intercept)")
    for name, search in searches.items():
        n_features, rank, expected = design_matrix_rank(search.best_estimator_, train)
        full_rank = rank == expected
        print(
            f"  {name:<10} X.shape[1]={n_features}  rank([1, X])={rank}  "
            f"X.shape[1]+1={expected}  full_rank={full_rank}"
        )
        assert full_rank, f"{name} design matrix is rank-deficient"


if __name__ == "__main__":
    main()

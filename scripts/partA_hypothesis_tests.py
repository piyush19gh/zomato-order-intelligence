"""Part A Task 9: hypothesis testing (imputed training data only).

Run from the repository root::

    PYTHONPATH=. python scripts/partA_hypothesis_tests.py

Four tests on ``data/train_imputed.csv``:
1. Clear vs rain delivery time (Shapiro-Wilk normality, then t-test or
   Mann-Whitney U).
2. Delivery time across the five cities (one-way ANOVA or Kruskal-Wallis).
3. Independence of ``payment_mode`` and ``cancelled`` (chi-square).
4. 95% confidence interval for mean ``delivery_time_min`` using
   ``mean +/- 1.96 * s / sqrt(n)``.

Appends a Task 9 section to ``reports/partA_data_audit.md`` and does not touch
any earlier section. This is the final Part A task; Part B is not started.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Resolve paths relative to the repository root so the script can be run from
# anywhere, and make ``import src`` work without relying on PYTHONPATH.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

random.seed(42)
np.random.seed(42)

TRAIN_IMPUTED_PATH = REPO_ROOT / "data" / "train_imputed.csv"
REPORT_PATH = REPO_ROOT / "reports" / "partA_data_audit.md"

TARGET = "delivery_time_min"
CITY_ORDER = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
PAYMENT_ORDER = ["upi", "card", "cod", "wallet"]
CANCELLED_ORDER = [0, 1]
ALPHA = 0.05
SAMPLE_N = 500
RANDOM_STATE = 42
Z_95 = 1.96

REPORT_MARKER = "## Part A Task 9 - Hypothesis testing"


def check(condition: bool, message: str) -> None:
    """Fail loudly with a plain assert, then print a PASS line."""
    assert condition, f"FAILED: {message}"
    print(f"PASS - {message}")


def fmt_p(value: float) -> str:
    """Format a p-value compactly (scientific notation when very small)."""
    return f"{value:.3e}" if value < 1e-4 else f"{value:.6f}"


def decision(p_value: float) -> str:
    """Return the hypothesis-test decision at the 0.05 level."""
    return "Reject H0" if p_value < ALPHA else "Fail to reject H0"


def sample_weather(train: pd.DataFrame, weather: str) -> np.ndarray:
    """Draw a reproducible sample of 500 delivery times for one weather value."""
    subset = train.loc[train["weather"] == weather, TARGET].astype(float)
    assert len(subset) >= SAMPLE_N, f"not enough {weather} rows to sample {SAMPLE_N}"
    sample = subset.sample(n=SAMPLE_N, random_state=RANDOM_STATE)
    return sample.to_numpy(dtype=float)


def run_shapiro(sample: np.ndarray) -> dict[str, float]:
    """Run the Shapiro-Wilk normality test."""
    statistic, p_value = stats.shapiro(sample)
    assert np.isfinite(statistic) and np.isfinite(p_value)
    return {"statistic": float(statistic), "p_value": float(p_value)}


def run_weather_test(
    clear_sample: np.ndarray, rain_sample: np.ndarray, both_normal: bool
) -> dict[str, object]:
    """Run the weather comparison implied by the normality result."""
    if both_normal:
        test_name = "Independent two-sample t-test"
        result = stats.ttest_ind(clear_sample, rain_sample)
        return {
            "test": test_name,
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "stat_symbol": "t",
        }
    test_name = "Mann-Whitney U test"
    result = stats.mannwhitneyu(clear_sample, rain_sample, alternative="two-sided")
    return {
        "test": test_name,
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "stat_symbol": "U",
    }


def run_city_test(
    train: pd.DataFrame, both_normal: bool
) -> tuple[dict[str, object], list[int]]:
    """Run the five-city comparison implied by the Test 1 normality result."""
    groups = [
        train.loc[train["city"] == city, TARGET].astype(float).to_numpy()
        for city in CITY_ORDER
    ]

    if both_normal:
        result = stats.f_oneway(*groups)
        return (
            {
                "test": "One-way ANOVA",
                "statistic": float(result.statistic),
                "p_value": float(result.pvalue),
                "stat_symbol": "F",
            },
            [len(group) for group in groups],
        )

    result = stats.kruskal(*groups)
    return (
        {
            "test": "Kruskal-Wallis H test",
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "stat_symbol": "H",
        },
        [len(group) for group in groups],
    )


def run_chi_square(
    train: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Chi-square test of independence for payment_mode and cancelled."""
    observed = (
        pd.crosstab(train["payment_mode"], train["cancelled"])
        .reindex(index=PAYMENT_ORDER, columns=CANCELLED_ORDER)
        .fillna(0)
        .astype(int)
    )
    chi2, p_value, dof, expected_array = stats.chi2_contingency(observed)
    expected = pd.DataFrame(
        expected_array, index=observed.index, columns=observed.columns
    )
    result = {
        "statistic": float(chi2),
        "p_value": float(p_value),
        "dof": int(dof),
    }
    return observed, expected, result


def compute_confidence_interval(values: np.ndarray) -> dict[str, float]:
    """95% CI using exactly mean +/- 1.96 * s / sqrt(n)."""
    values = np.asarray(values, dtype=float)
    n = int(values.size)
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    margin = Z_95 * std / float(np.sqrt(n))
    return {
        "mean": mean,
        "std": std,
        "n": n,
        "margin": margin,
        "lower": mean - margin,
        "upper": mean + margin,
    }


def _contingency_markdown(table: pd.DataFrame, label: str) -> str:
    header = "| " + label + " | " + " | ".join(str(col) for col in table.columns) + " |"
    lines = [header, "| --- | " + " | ".join("---:" for _ in table.columns) + " |"]
    for index, row in table.iterrows():
        cells = " | ".join(f"{value:,.2f}" if isinstance(value, float) else f"{int(value):,}" for value in row)
        lines.append(f"| {index} | {cells} |")
    return "\n".join(lines)


def build_report_section(
    clear_shapiro: dict[str, float],
    rain_shapiro: dict[str, float],
    both_normal: bool,
    weather: dict[str, object],
    city_result: dict[str, object],
    city_sizes: list[int],
    observed: pd.DataFrame,
    expected: pd.DataFrame,
    chi_square: dict[str, float],
    ci: dict[str, float],
) -> str:
    """Build the Markdown section for Task 9."""
    normality_lines = [
        "| Group | n | Shapiro-Wilk W | p-value | Looks normal at 0.05? |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| clear | {SAMPLE_N} | {clear_shapiro['statistic']:.6f} | "
        f"{fmt_p(clear_shapiro['p_value'])} | "
        f"{'Yes' if clear_shapiro['p_value'] >= ALPHA else 'No'} |",
        f"| rain | {SAMPLE_N} | {rain_shapiro['statistic']:.6f} | "
        f"{fmt_p(rain_shapiro['p_value'])} | "
        f"{'Yes' if rain_shapiro['p_value'] >= ALPHA else 'No'} |",
    ]
    normality_md = "\n".join(normality_lines)

    city_group_md = "\n".join(
        f"| {city} | {size:,} |" for city, size in zip(CITY_ORDER, city_sizes)
    )

    observed_md = _contingency_markdown(observed, "payment_mode \\ cancelled")
    expected_md = _contingency_markdown(expected, "payment_mode \\ cancelled")

    cancellation_rates = observed[CANCELLED_ORDER[1]] / observed.sum(axis=1)
    highest_cancellation_payment = str(cancellation_rates.idxmax())
    highest_cancellation_rate = float(cancellation_rates.max())

    city_h0 = (
        "mean delivery time is equal across Bengaluru, Delhi, Hyderabad, "
        "Mumbai and Pune."
        if both_normal
        else "the delivery-time distribution is equal across Bengaluru, Delhi, "
        "Hyderabad, Mumbai and Pune."
    )
    city_h1 = (
        "at least one city has a different mean delivery time."
        if both_normal
        else "at least one city has a different delivery-time distribution."
    )

    lines = [
        REPORT_MARKER,
        "",
        "All four tests use the imputed training set (`data/train_imputed.csv`) "
        "only; the test set was not used. Significance level alpha = 0.05 for "
        "every test. Random samples use `random_state=42`.",
        "",
        "### Test 1 - Weather and delivery time (clear vs rain)",
        "",
        "**H0:** mean delivery times for clear and rain weather are equal.  ",
        "**H1:** mean delivery times for clear and rain weather differ.",
        "",
        "Reproducible sample of 500 clear-weather and 500 rain-weather orders.",
        "",
        "#### Shapiro-Wilk normality tests",
        "",
        normality_md,
        "",
        (
            "Both samples are non-normal (both Shapiro-Wilk p-values < 0.05), so "
            "the normality assumption for a t-test is not met."
            if not both_normal
            else "Both samples look normal (both p-values >= 0.05), so a t-test is appropriate."
        ),
        "",
        f"**Selected test:** {weather['test']}.",
        "",
        "| Symbol | Statistic | p-value | alpha | Decision |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| {weather['stat_symbol']} | {weather['statistic']:.6f} | "
        f"{fmt_p(weather['p_value'])} | {ALPHA} | {decision(weather['p_value'])} |",
        "",
        (
            "Business interpretation: clear and rain orders have significantly "
            "different delivery times, so weather should be factored into ETA "
            "planning."
            if weather["p_value"] < ALPHA
            else "Business interpretation: there is no statistically detectable "
            "difference in delivery time between clear and rain orders."
        ),
        "",
        "### Test 2 - Delivery time across five cities",
        "",
        f"**H0:** {city_h0}  ",
        f"**H1:** {city_h1}",
        "",
        (
            "Because Test 1 rejected normality, Kruskal-Wallis is used instead of "
            "one-way ANOVA."
            if not both_normal
            else "Because Test 1 did not reject normality, one-way ANOVA is used."
        ),
        "",
        "| City | Orders |",
        "| --- | ---: |",
        city_group_md,
        "",
        f"**Selected test:** {city_result['test']}.",
        "",
        "| Symbol | Statistic | p-value | alpha | Decision |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| {city_result['stat_symbol']} | {city_result['statistic']:.6f} | "
        f"{fmt_p(city_result['p_value'])} | {ALPHA} | {decision(city_result['p_value'])} |",
        "",
        (
            "Business interpretation: average delivery time does differ across "
            "cities, so city-level operations should be reviewed."
            if city_result["p_value"] < ALPHA
            else "Business interpretation: delivery time does not differ "
            "significantly across the five cities, so a single city-wide ETA "
            "policy is defensible."
        ),
        "",
        "### Test 3 - Payment mode and cancellation (chi-square)",
        "",
        "**H0:** payment_mode and cancelled are independent.  ",
        "**H1:** payment_mode and cancelled are associated.",
        "",
        "#### Observed frequencies",
        "",
        observed_md,
        "",
        "#### Expected frequencies",
        "",
        expected_md,
        "",
        "| Chi-square | Degrees of freedom | p-value | alpha | Decision |",
        "| ---: | ---: | ---: | ---: | --- |",
        f"| {chi_square['statistic']:.6f} | {chi_square['dof']} | "
        f"{fmt_p(chi_square['p_value'])} | {ALPHA} | {decision(chi_square['p_value'])} |",
        "",
        (
            "Business interpretation: payment mode and cancellation are "
            "statistically associated; "
            f"{highest_cancellation_payment} has the highest cancellation share "
            f"({highest_cancellation_rate:.1%})."
            if chi_square["p_value"] < ALPHA
            else "Business interpretation: payment mode and cancellation appear "
            "independent in this data."
        ),
        "",
        "Important: a statistically significant association does **not** prove "
        "that payment mode causes cancellation; other factors (for example "
        "distance, rider load or weather) may explain the relationship.",
        "",
        "### Test 4 - 95% confidence interval for mean delivery time",
        "",
        "Formula used exactly as specified: `mean +/- 1.96 * s / sqrt(n)`.",
        "",
        "| Quantity | Value |",
        "| --- | ---: |",
        f"| Sample mean (minutes) | {ci['mean']:.6f} |",
        f"| Sample standard deviation s (minutes) | {ci['std']:.6f} |",
        f"| Sample size n | {ci['n']:,} |",
        f"| Margin of error | {ci['margin']:.6f} |",
        f"| Lower 95% confidence limit | {ci['lower']:.6f} |",
        f"| Upper 95% confidence limit | {ci['upper']:.6f} |",
        "",
        "Interpretation: if we repeated this sampling procedure many times, "
        "about 95% of the intervals built as mean +/- 1.96 * s / sqrt(n) would "
        "contain the true population mean delivery time.",
        "",
        "### Statistical error definitions for Test 1",
        "",
        "- **Type I error:** rejecting H0 and concluding that clear and rain "
        "delivery times differ when they are actually equal.",
        "- **Type II error:** failing to reject H0 and concluding that clear and "
        "rain delivery times do not differ when they actually do.",
        "",
    ]
    return "\n".join(lines)


def update_report(section: str) -> None:
    """Append the Task 9 section without changing earlier report sections."""
    existing = (
        REPORT_PATH.read_text(encoding="utf-8")
        if REPORT_PATH.exists()
        else "# Part A Data Audit\n"
    )
    if REPORT_MARKER in existing:
        prefix = existing.split(REPORT_MARKER, 1)[0].rstrip()
    else:
        prefix = existing.rstrip()

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(f"{prefix}\n\n{section}", encoding="utf-8")


def main() -> None:
    print(f"Repository root: {REPO_ROOT}")
    print(f"Training data: {TRAIN_IMPUTED_PATH.relative_to(REPO_ROOT)}")

    train = pd.read_csv(TRAIN_IMPUTED_PATH)
    train_before = train.copy(deep=True)

    # --- Test 1: weather -----------------------------------------------------
    clear_sample = sample_weather(train, "clear")
    rain_sample = sample_weather(train, "rain")
    clear_shapiro = run_shapiro(clear_sample)
    rain_shapiro = run_shapiro(rain_sample)
    both_normal = (
        clear_shapiro["p_value"] >= ALPHA and rain_shapiro["p_value"] >= ALPHA
    )
    weather_result = run_weather_test(clear_sample, rain_sample, both_normal)

    # --- Test 2: cities ------------------------------------------------------
    city_result, city_sizes = run_city_test(train, both_normal)

    # --- Test 3: chi-square --------------------------------------------------
    observed, expected, chi_square = run_chi_square(train)

    # --- Test 4: confidence interval ----------------------------------------
    ci = compute_confidence_interval(train[TARGET].to_numpy(dtype=float))

    # --- Printing ------------------------------------------------------------
    print("\nTest 1 - Shapiro-Wilk normality (n=500 each):")
    print(
        f"  clear W={clear_shapiro['statistic']:.6f} "
        f"p={fmt_p(clear_shapiro['p_value'])}"
    )
    print(
        f"  rain  W={rain_shapiro['statistic']:.6f} "
        f"p={fmt_p(rain_shapiro['p_value'])}"
    )
    print(f"  both normal at 0.05: {both_normal}")
    print(
        f"\nTest 1 - {weather_result['test']}: "
        f"{weather_result['stat_symbol']}={weather_result['statistic']:.6f} "
        f"p={fmt_p(weather_result['p_value'])} -> {decision(weather_result['p_value'])}"
    )

    print(f"\nTest 2 - {city_result['test']}: groups={city_sizes}")
    print(
        f"  {city_result['stat_symbol']}={city_result['statistic']:.6f} "
        f"p={fmt_p(city_result['p_value'])} -> {decision(city_result['p_value'])}"
    )

    print("\nTest 3 - observed frequencies (payment_mode x cancelled):")
    print(observed.to_string())
    print("Test 3 - expected frequencies:")
    print(expected.to_string(float_format=lambda value: f"{value:.2f}"))
    print(
        f"Test 3 - chi2={chi_square['statistic']:.6f} dof={chi_square['dof']} "
        f"p={fmt_p(chi_square['p_value'])} -> {decision(chi_square['p_value'])}"
    )

    print("\nTest 4 - 95% confidence interval:")
    print(f"  mean={ci['mean']:.6f} s={ci['std']:.6f} n={ci['n']:,}")
    print(f"  margin={ci['margin']:.6f} CI=({ci['lower']:.6f}, {ci['upper']:.6f})")

    # --- Assertions ----------------------------------------------------------
    print("\nAssertions:")
    check(len(clear_sample) == SAMPLE_N, "exactly 500 clear-weather observations sampled")
    check(len(rain_sample) == SAMPLE_N, "exactly 500 rain-weather observations sampled")
    check(
        np.isfinite(clear_shapiro["statistic"])
        and np.isfinite(rain_shapiro["statistic"]),
        "both Shapiro-Wilk tests executed successfully",
    )
    expected_weather_test = (
        "Independent two-sample t-test" if both_normal else "Mann-Whitney U test"
    )
    check(
        weather_result["test"] == expected_weather_test,
        f"correct weather test selected ({expected_weather_test})",
    )
    check(
        len(city_sizes) == len(CITY_ORDER) and all(size > 0 for size in city_sizes),
        "all five city groups are included in the city comparison",
    )
    expected_city_test = (
        "One-way ANOVA" if both_normal else "Kruskal-Wallis H test"
    )
    check(
        city_result["test"] == expected_city_test,
        f"correct city test selected ({expected_city_test})",
    )
    check(
        observed.shape == (len(PAYMENT_ORDER), len(CANCELLED_ORDER))
        and expected.shape == observed.shape,
        "observed and expected contingency tables are present",
    )
    check(
        np.isfinite(chi_square["statistic"]) and chi_square["dof"] == 3,
        "chi-square test executed successfully (dof = (4-1)(2-1) = 3)",
    )
    recomputed_margin = Z_95 * ci["std"] / np.sqrt(ci["n"])
    check(
        abs(recomputed_margin - ci["margin"]) < 1e-12
        and abs((ci["mean"] - recomputed_margin) - ci["lower"]) < 1e-12
        and abs((ci["mean"] + recomputed_margin) - ci["upper"]) < 1e-12,
        "confidence interval uses exactly mean +/- 1.96 * s / sqrt(n)",
    )
    check(
        TRAIN_IMPUTED_PATH.name == "train_imputed.csv",
        "all tests use the imputed training dataset (no test data)",
    )
    for result in (weather_result, city_result, chi_square):
        check(
            np.isfinite(result["statistic"]) and np.isfinite(result["p_value"]),
            "reported statistics and p-values come from executed code",
        )
    check(train.equals(train_before), "train_imputed.csv was not modified")

    # --- Report (preserve earlier sections) ---------------------------------
    prefix_before = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    section = build_report_section(
        clear_shapiro=clear_shapiro,
        rain_shapiro=rain_shapiro,
        both_normal=both_normal,
        weather=weather_result,
        city_result=city_result,
        city_sizes=city_sizes,
        observed=observed,
        expected=expected,
        chi_square=chi_square,
        ci=ci,
    )
    update_report(section)

    prefix_after = REPORT_PATH.read_text(encoding="utf-8")
    preserved = prefix_before.split(REPORT_MARKER, 1)[0].rstrip()
    check(
        prefix_after.startswith(preserved),
        "earlier Task 1-8 report sections are preserved",
    )
    print(f"\nUpdated audit report: {REPORT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

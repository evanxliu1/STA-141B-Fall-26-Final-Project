"""Analyze whether dropping the SAT changed UC applications, admissions, and enrollment."""

import sqlite3
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from linearmodels.panel import PanelOLS

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_DIR / "data" / "uc_sat.sqlite"
TABLES_DIR = PROJECT_DIR / "output" / "tables"
FIGURES_DIR = PROJECT_DIR / "output" / "figures"

START_YEAR = 2013
END_YEAR = 2025
POLICY_YEAR = 2021

QUARTILE_LABELS = ["Q1 (least poor)", "Q2", "Q3", "Q4 (poorest)"]
QUARTILE_COLORS = {
    "Q1 (least poor)": "#2b6cb0",
    "Q2": "#63a4d8",
    "Q3": "#e8a33d",
    "Q4 (poorest)": "#c0392b",
}


def load_panel():
    """Load the school-by-year panel from SQLite and build analysis variables."""
    con = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql(
            "SELECT * FROM panel WHERE fall_term BETWEEN ? AND ?",
            con,
            params=(START_YEAR, END_YEAR),
        )
    finally:
        con.close()

    # Keep schools with steady coverage and at least 5 pre-policy applicants per year.
    years_observed = df.groupby("cds")["fall_term"].nunique()
    pre_avg_apps = df[df["fall_term"] < POLICY_YEAR].groupby("cds")["applicants"].mean()
    valid_schools = years_observed[years_observed >= 10].index.intersection(
        pre_avg_apps[pre_avg_apps >= 5].index
    )
    df = df[df["cds"].isin(valid_schools)].copy()

    df["post"] = (df["fall_term"] >= POLICY_YEAR).astype(int)
    df["frpm10"] = df["frpm_pct"] * 10.0

    school_poverty = df.groupby("cds")["frpm_pct"].transform("first")
    df["quartile"] = pd.qcut(school_poverty, 4, labels=QUARTILE_LABELS)

    for col in ("applicants", "admits", "enrollees"):
        df[f"log_{col}"] = np.log(df[col].clip(lower=1))
    df["admit_rate"] = df["admits"] / df["applicants"]

    return df.reset_index(drop=True)


def run_fe_ols(panel_df, outcome, regressors):
    """Fit two-way fixed effects OLS (school and year) with school-clustered SEs."""
    subset = panel_df.dropna(subset=[outcome])
    model = PanelOLS(
        subset[outcome],
        subset[regressors],
        entity_effects=True,
        time_effects=True,
    )
    return model.fit(cov_type="clustered", cluster_entity=True)


def run_descriptives(df):
    """Compute indexed trends and applicant shares by school poverty quartile."""
    metrics = ["applicants", "admits", "enrollees"]
    totals = (
        df.groupby(["fall_term", "quartile"], observed=True)[metrics]
        .sum()
        .reset_index()
    )

    baseline = (
        totals[totals["fall_term"].between(2017, 2020)]
        .groupby("quartile", observed=True)[metrics]
        .mean()
    )

    for col in metrics:
        base_map = baseline[col].to_dict()
        totals[f"{col}_idx"] = 100.0 * totals[col] / totals["quartile"].map(base_map).astype(float)

    index_table = totals.pivot(
        index="fall_term", columns="quartile", values="applicants_idx"
    ).round(1)
    counts_table = totals.pivot(index="fall_term", columns="quartile", values="applicants")
    share_table = (100.0 * counts_table.div(counts_table.sum(axis=1), axis=0)).round(1)

    index_table.to_csv(TABLES_DIR / "applicants_index_by_quartile.csv")
    share_table.to_csv(TABLES_DIR / "applicant_share_by_quartile.csv")

    print("\nApplicants indexed to 2017-2020 average = 100:")
    print(index_table)
    print("\nShare of all UC applicants by poverty quartile (%):")
    print(share_table)
    return totals


def run_did(panel_df):
    """Estimate continuous and quartile difference-in-differences models."""
    panel_df["post_x_frpm10"] = panel_df["post"] * panel_df["frpm10"]

    outcomes = ["log_applicants", "log_admits", "log_enrollees", "admit_rate"]
    results = {}
    for outcome in outcomes:
        fit = run_fe_ols(panel_df, outcome, ["post_x_frpm10"])
        results[outcome] = {
            "coef_per_10pp_poverty": fit.params.iloc[0],
            "se": fit.std_errors.iloc[0],
            "p": fit.pvalues.iloc[0],
            "n": int(fit.nobs),
        }

    did_table = pd.DataFrame(results).T
    did_table.to_csv(TABLES_DIR / "did_results.csv")
    print("\nDiD estimate (change after 2021 per +10 pp school poverty):")
    print(did_table.round(4))

    quartile_cols = []
    for label in QUARTILE_LABELS[1:]:
        col_name = f"post_x_{label[:2]}"
        panel_df[col_name] = panel_df["post"] * (panel_df["quartile"] == label).astype(int)
        quartile_cols.append(col_name)

    q_fit = run_fe_ols(panel_df, "log_applicants", quartile_cols)
    q_table = pd.DataFrame(
        {"coef": q_fit.params, "se": q_fit.std_errors, "p": q_fit.pvalues}
    )
    q_table.to_csv(TABLES_DIR / "did_quartiles_log_applicants.csv")
    print("\nQuartile DiD for log(applicants) relative to Q1:")
    print(q_table.round(4))


def run_event_study(panel_df):
    """Estimate year-by-year poverty interactions using 2020 as the reference year."""
    ref_year = POLICY_YEAR - 1
    event_years = [yr for yr in range(START_YEAR, END_YEAR + 1) if yr != ref_year]
    term_index = panel_df.index.get_level_values("fall_term")

    year_cols = []
    for yr in event_years:
        col = f"y{yr}"
        panel_df[col] = (term_index == yr).astype(float) * panel_df["frpm10"]
        year_cols.append(col)

    pre_formula = ", ".join(f"y{yr} = 0" for yr in event_years if yr < ref_year)
    results = {}

    for outcome in ("log_applicants", "log_admits", "log_enrollees"):
        fit = run_fe_ols(panel_df, outcome, year_cols)
        coefs = fit.params.values
        ses = fit.std_errors.values
        results[outcome] = pd.DataFrame(
            {
                "year": event_years,
                "coef": coefs,
                "lo": coefs - 1.96 * ses,
                "hi": coefs + 1.96 * ses,
            }
        )
        pre_test = fit.wald_test(formula=pre_formula)
        print(f"\nEvent study {outcome}: joint pre-trend p = {pre_test.pval:.3f}")

    pd.concat(results).to_csv(TABLES_DIR / "event_study.csv")
    return results


def run_robustness(panel_df):
    """Run a fake-2017 placebo test and a trend-adjusted DiD specification."""
    term_index = panel_df.index.get_level_values("fall_term")

    # Placebo check on pre-policy years only.
    pre_only = panel_df[term_index < POLICY_YEAR].copy()
    pre_terms = pre_only.index.get_level_values("fall_term")
    pre_only["placebo_2017"] = (pre_terms >= 2017).astype(float) * pre_only["frpm10"]
    placebo_fit = run_fe_ols(pre_only, "log_applicants", ["placebo_2017"])
    print(
        f"\nPlacebo test (fake 2017 policy): coef = {placebo_fit.params.iloc[0]:.4f}, "
        f"p = {placebo_fit.pvalues.iloc[0]:.3f}"
    )

    # Allow a linear poverty-linked trend and test for a level break starting in 2021.
    panel_df["trend_x_frpm10"] = (term_index - (POLICY_YEAR - 1)) * panel_df["frpm10"]
    outcomes = ["log_applicants", "log_admits", "log_enrollees", "admit_rate"]
    rows = {}
    for outcome in outcomes:
        fit = run_fe_ols(panel_df, outcome, ["post_x_frpm10", "trend_x_frpm10"])
        rows[outcome] = {
            "post_break_per_10pp": fit.params["post_x_frpm10"],
            "se": fit.std_errors["post_x_frpm10"],
            "p": fit.pvalues["post_x_frpm10"],
            "pre_trend_per_year": fit.params["trend_x_frpm10"],
        }

    trend_table = pd.DataFrame(rows).T
    trend_table.to_csv(TABLES_DIR / "did_trend_adjusted.csv")
    print("\nTrend-adjusted DiD (level break after 2021 controlling for pre-trend):")
    print(trend_table.round(4))


def run_pipeline(df):
    """Compare annual applicants, admit rate, and yield before vs after 2021 by quartile."""
    recent = df[df["fall_term"] >= 2017].copy()
    recent["period"] = np.where(recent["fall_term"] >= POLICY_YEAR, "2021-25", "2017-20")

    metrics = ["applicants", "admits", "enrollees"]
    summary = recent.groupby(["quartile", "period"], observed=True)[metrics].sum()

    period_years = np.where(
        summary.index.get_level_values("period") == "2021-25",
        END_YEAR - POLICY_YEAR + 1,
        POLICY_YEAR - 2017,
    )
    summary = summary.div(period_years, axis=0).round(0)
    summary["admit_rate_%"] = (100.0 * summary["admits"] / summary["applicants"]).round(1)
    summary["yield_%"] = (100.0 * summary["enrollees"] / summary["admits"]).round(1)

    summary.to_csv(TABLES_DIR / "pipeline_by_quartile.csv")
    print("\nAdmissions pipeline by poverty quartile (annual averages):")
    print(summary)

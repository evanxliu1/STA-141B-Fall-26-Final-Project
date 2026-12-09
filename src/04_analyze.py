"""Analyze whether dropping the SAT changed UC applications, admissions, and enrollment."""

# import libraries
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

# constants
START_YEAR = 2013
END_YEAR = 2025
POLICY_YEAR = 2021
# first fall term of the later post-policy years. 
# Fall 2021-22 application overlapped covid disruption
# 2023 on is still test-free but after that disruption
LATE_POST_YEAR = 2023

QUARTILE_LABELS = ["Q1 (lowest low-income share)", "Q2", "Q3", "Q4 (highest low-income share)"]
QUARTILE_COLORS = {
    "Q1 (lowest low-income share)": "#2b6cb0",
    "Q2": "#63a4d8",
    "Q3": "#e8a33d",
    "Q4 (highest low-income share)": "#c0392b",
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
    # AI helped me understand the importance of keeping schools with steady coverage (code is written by me)
    years_observed = df.groupby("cds")["fall_term"].nunique()
    pre_avg_apps = df[df["fall_term"] < POLICY_YEAR].groupby("cds")["applicants"].mean()
    valid_schools = years_observed[years_observed >= 10].index.intersection(
        pre_avg_apps[pre_avg_apps >= 5].index
    )
    df = df[df["cds"].isin(valid_schools)].copy()

    # post is 1 from fall 2021 on. frpm10 is the low-income share in 10 point steps
    df["post"] = (df["fall_term"] >= POLICY_YEAR).astype(int)
    df["frpm10"] = df["frpm_pct"] * 10.0

    # assign quartiles at the school level so each group has an equal number of schools
    school_frpm = df.groupby("cds")["frpm_pct"].first()
    quartiles = pd.qcut(school_frpm, 4, labels=QUARTILE_LABELS)
    df["quartile"] = pd.Categorical(
        df["cds"].map(quartiles), categories=QUARTILE_LABELS, ordered=True
    )

    # build interaction terms once here for the DiD and trend models
    is_early = (df["fall_term"] >= POLICY_YEAR) & (df["fall_term"] < LATE_POST_YEAR)
    is_late = df["fall_term"] >= LATE_POST_YEAR
    df["post_x_frpm10"] = df["post"] * df["frpm10"]
    df["early_x_frpm10"] = is_early.astype(int) * df["frpm10"]
    df["late_x_frpm10"] = is_late.astype(int) * df["frpm10"]
    df["trend_x_frpm10"] = (df["fall_term"] - (POLICY_YEAR - 1)) * df["frpm10"]

    for col in ("applicants", "admits", "enrollees"):
        df[f"log_{col}"] = np.log(df[col].clip(lower=1))
    df["admit_rate"] = df["admits"] / df["applicants"]

    return df.reset_index(drop=True)


# weight admit_rate by applicant count so small schools don't add noise
WEIGHTS_BY_OUTCOME = {"admit_rate": "applicants"}


def run_fe_ols(panel_df, outcome, regressors):
    """Fit two-way fixed effects OLS (school and year) with school-clustered SEs.

    Outcomes listed in WEIGHTS_BY_OUTCOME are weighted by the named column.
    """
    subset = panel_df.dropna(subset=[outcome])
    weight_col = WEIGHTS_BY_OUTCOME.get(outcome)
    model = PanelOLS(
        subset[outcome],
        subset[regressors],
        weights=subset[weight_col] if weight_col else None,
        entity_effects=True,
        time_effects=True,
    )
    return model.fit(cov_type="clustered", cluster_entity=True)


def run_descriptives(df):
    """Compute indexed trends and applicant shares by low-income share quartile."""
    metrics = ["applicants", "admits", "enrollees"]
    totals = (
        df.groupby(["fall_term", "quartile"], observed=True)[metrics]
        .sum()
        .reset_index()
    )

    # 2017-2020 average is the baseline, set to 100.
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
    print("\nShare of all UC applicants by low-income share quartile (%):")
    print(share_table)
    return totals


def run_did(panel_df):
    """Estimate continuous and quartile difference-in-differences models."""
    # Change after 2021 for each extra 10 points of low-income share (post_x_frpm10, built in load_panel).
    outcomes = ["log_applicants", "log_admits", "log_enrollees", "admit_rate"]
    results = {}
    for outcome in outcomes:
        fit = run_fe_ols(panel_df, outcome, ["post_x_frpm10"])
        results[outcome] = {
            "coef_per_10pp_low_income_share": fit.params.iloc[0],
            "se": fit.std_errors.iloc[0],
            "p": fit.pvalues.iloc[0],
            "n": int(fit.nobs),
        }

    did_table = pd.DataFrame(results).T
    did_table.to_csv(TABLES_DIR / "did_results.csv")
    print("\nDiD estimate (change after 2021 per +10 pp low-income share):")
    print(did_table.round(4))

    # Q2, Q3, and Q4 after 2021, compared with Q1.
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
    """Estimate year-by-year low-income share interactions using 2020 as the reference year."""
    # Leave out 2020 so every other year is compared with it.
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
    pretrend_p = {}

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
        pretrend_p[outcome] = pre_test.pval

    pd.concat(results).to_csv(TABLES_DIR / "event_study.csv")
    return results, pretrend_p

# AI helped me understand and write the placebo test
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

    # Allow a linear low-income-share-linked trend and test for a level break starting in 2021
    # (trend_x_frpm10 and post_x_frpm10 are built in load_panel).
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

    return {"coef": placebo_fit.params.iloc[0], "p": placebo_fit.pvalues.iloc[0]}


def run_early_late(panel_df):
    """Split post-policy effect into early (2021-22) and late (2023+) years."""
    outcomes = ["log_applicants", "log_admits", "log_enrollees", "admit_rate"]
    specs = [
        ("plain", ["early_x_frpm10", "late_x_frpm10"]),
        ("trend_adjusted", ["early_x_frpm10", "late_x_frpm10", "trend_x_frpm10"]),
    ]

    rows = []
    for spec_name, regressors in specs:
        for outcome in outcomes:
            fit = run_fe_ols(panel_df, outcome, regressors)
            wald = fit.wald_test(formula="early_x_frpm10 = late_x_frpm10")
            rows.append({
                "spec": spec_name,
                "outcome": outcome,
                "early_coef_per_10pp": fit.params["early_x_frpm10"],
                "early_se": fit.std_errors["early_x_frpm10"],
                "early_p": fit.pvalues["early_x_frpm10"],
                "late_coef_per_10pp": fit.params["late_x_frpm10"],
                "late_se": fit.std_errors["late_x_frpm10"],
                "late_p": fit.pvalues["late_x_frpm10"],
                "p_early_equals_late": wald.pval,
            })

    table = pd.DataFrame(rows).set_index(["spec", "outcome"])
    table.to_csv(TABLES_DIR / "did_early_late.csv")
    print(f"\nEarly (2021-22) vs late ({LATE_POST_YEAR}+) DiD:")
    print(table.round(4))


def save_diagnostics(pretrend_p, placebo):
    """Save pre-trend and placebo test results to one table."""
    rows = []
    for outcome, p in pretrend_p.items():
        rows.append({
            "check": f"event study joint pre-trend test ({outcome})",
            "estimate": np.nan,
            "p": p,
        })
    rows.append({
        "check": "placebo: fake 2017 policy (log_applicants)",
        "estimate": placebo["coef"],
        "p": placebo["p"],
    })

    table = pd.DataFrame(rows)
    table["passes_at_5pct"] = table["p"] >= 0.05
    table.to_csv(TABLES_DIR / "diagnostics.csv", index=False)
    print("\nDiagnostics:")
    print(table.round(4))


# full pipline
def run_pipeline(df):
    """Compare annual applicants, admit rate, and yield before vs after 2021 by quartile."""
    recent = df[df["fall_term"] >= 2017].copy()
    # Split the recent years into before and after the policy.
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
    print("\nAdmissions pipeline by low-income share quartile (annual averages):")
    print(summary)


def make_figures(df, totals, event_results):
    """Generate Figures."""
    # Figure 1: Indexed applicants, admits, and enrollees by low-income share quartile.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, metric in zip(axes, ("applicants", "admits", "enrollees")):
        for label, group in totals.groupby("quartile", observed=True):
            ax.plot(
                group["fall_term"],
                group[f"{metric}_idx"],
                marker="o",
                markersize=3,
                color=QUARTILE_COLORS[label],
                label=label,
            )
        ax.axvline(POLICY_YEAR - 0.5, color="black", linestyle="--", linewidth=1)
        ax.axhline(100, color="gray", linewidth=0.6)
        ax.set_title(metric.capitalize())
        ax.set_xlabel("Fall entering term")

    axes[0].set_ylabel("Index (2017-20 average = 100)")
    axes[0].legend(title="Low-income share quartile", fontsize=8)
    fig.suptitle(
        "UC applicants, admits, and enrollees from CA public high schools by low-income share\n"
        "(dashed line: SAT/ACT no longer considered starting fall 2021)"
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_index_by_quartile.png", dpi=150)
    plt.close(fig)

    # Figure 2: Event study estimates with 95% confidence intervals.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    series_spec = [
        ("log_applicants", "Applicants", "#c0392b", -0.15),
        ("log_admits", "Admits", "#2b6cb0", 0.0),
        ("log_enrollees", "Enrollees", "#2f855a", 0.15),
    ]
    for outcome, label, color, offset in series_spec:
        ev = event_results[outcome]
        yerr_lo = (ev["coef"] - ev["lo"]) * 100.0
        yerr_hi = (ev["hi"] - ev["coef"]) * 100.0
        ax.errorbar(
            ev["year"] + offset,
            ev["coef"] * 100.0,
            yerr=[yerr_lo, yerr_hi],
            fmt="o",
            markersize=4,
            capsize=2,
            color=color,
            label=label,
        )

    ax.axhline(0, color="gray", linewidth=0.8)
    ax.axvline(POLICY_YEAR - 0.5, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel(f"Fall entering term ({POLICY_YEAR - 1} = reference)")
    ax.set_ylabel("% difference per +10 pp low-income share")
    ax.set_title("Event study: relative change for schools with a higher low-income share after 2021")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_event_study.png", dpi=150)
    plt.close(fig)

    # Figure 3: School-level scatter of low-income share vs percent change in applicants.
    pre_apps = (
        df[df["fall_term"].between(2017, POLICY_YEAR - 1)]
        .groupby("cds")["applicants"]
        .mean()
    )
    post_apps = df[df["fall_term"] >= POLICY_YEAR].groupby("cds")["applicants"].mean()
    frpm = df.groupby("cds")["frpm_pct"].first()

    school_chg = pd.DataFrame({"frpm": frpm, "pre": pre_apps, "post": post_apps}).dropna()
    school_chg["pct_change"] = (100.0 * (school_chg["post"] / school_chg["pre"] - 1.0)).clip(-100, 300)

    slope, intercept = np.polyfit(school_chg["frpm"] * 100.0, school_chg["pct_change"], 1)
    x_grid = np.linspace(0, 100, 50)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(
        school_chg["frpm"] * 100.0,
        school_chg["pct_change"],
        s=8,
        alpha=0.35,
        color="#555555",
    )
    ax.plot(x_grid, slope * x_grid + intercept, color="#c0392b", linewidth=2)
    ax.axhline(0, color="gray", linewidth=0.6)
    ax.set_xlabel("Low-income share: % eligible for free/reduced-price meals (2019-20)")
    ax.set_ylabel("% change in UC applicants\n(2021-25 avg vs 2017-20 avg)")
    ax.set_title(f"Change in UC applicants by low-income share ({len(school_chg)} schools)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_scatter.png", dpi=150)
    plt.close(fig)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_panel()
    print(f"Schools in analysis: {df['cds'].nunique():,} | school-years: {len(df):,}")
    print(df.groupby("quartile", observed=True)["frpm_pct"].agg(["min", "max", "mean"]).round(2))

    totals = run_descriptives(df)
    panel_df = df.set_index(["cds", "fall_term"])

    run_did(panel_df)
    event_results, pretrend_p = run_event_study(panel_df)
    placebo = run_robustness(panel_df)
    run_early_late(panel_df)
    save_diagnostics(pretrend_p, placebo)
    run_pipeline(df)
    make_figures(df, totals, event_results)

    print(f"\nSaved tables to {TABLES_DIR}")
    print(f"Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()

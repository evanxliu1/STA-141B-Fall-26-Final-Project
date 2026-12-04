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

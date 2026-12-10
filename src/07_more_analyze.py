"""Additional figures and summary comparison table from outputs of scripts 04-06."""

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_DIR / "output" / "tables"
FIGURES_DIR = PROJECT_DIR / "output" / "figures"
MAP_PATH = PROJECT_DIR / "output" / "school_effects_map.html"

POLICY_YEAR = 2021

PERIOD_COLORS = {
    "2021-22": "#c0392b",
    "2023-25": "#2b6cb0",
}

QUARTILE_LABELS = {
    "Q1 (lowest low-income share)": "Q1\n(Lowest)",
    "Q2": "Q2",
    "Q3": "Q3",
    "Q4 (highest low-income share)": "Q4\n(Highest)",
}


def method_comparison():
    """Combine applicant effect estimates from DiD and ML models into one table."""
    did = pd.read_csv(TABLES_DIR / "did_early_late.csv")
    did = did[did["outcome"] == "log_applicants"].set_index("spec")
    ml = pd.read_csv(TABLES_DIR / "ml_effect_slopes.csv").set_index("comparison")

    rows = []
    for spec, method_name in [("plain", "Plain DiD"), ("trend_adjusted", "Trend-Adjusted DiD")]:
        for period, prefix in [("2021-22", "early"), ("2023-25", "late")]:
            rows.append({
                "method": method_name,
                "period": period,
                "estimate": 100.0 * did.loc[spec, f"{prefix}_coef_per_10pp"],
                "se": 100.0 * did.loc[spec, f"{prefix}_se"],
                "p": did.loc[spec, f"{prefix}_p"],
            })

    ml_entries = [
        ("ML Counterfactual", "2021-22", "early years 2021-22"),
        ("ML Counterfactual", "2023-25", "later years 2023-25"),
        ("ML Placebo (No Policy)", "2019-20 placebo", "placebo 2019-20 (no policy)"),
    ]
    for method_name, period, key in ml_entries:
        rows.append({
            "method": method_name,
            "period": period,
            "estimate": ml.loc[key, "pct_per_10pp_low_income"],
            "se": ml.loc[key, "se"],
            "p": ml.loc[key, "p"],
        })

    table = pd.DataFrame(rows)
    table["lo"] = table["estimate"] - 1.96 * table["se"]
    table["hi"] = table["estimate"] + 1.96 * table["se"]
    table.round(4).to_csv(TABLES_DIR / "method_comparison.csv", index=False)
    return table


def fig_method_comparison(table):
    """Plot applicant effect estimates and 95% CIs across estimators."""
    methods = [
        "Plain DiD",
        "Trend-Adjusted DiD",
        "ML Counterfactual",
        "ML Placebo (No Policy)",
    ]
    fig, ax = plt.subplots(figsize=(8, 4))

    for i, method in enumerate(methods):
        sub = table[table["method"] == method]
        base_y = len(methods) - 1 - i

        for _, row in sub.iterrows():
            period = row["period"]
            if period == "2021-22":
                y = base_y + 0.13
                color = PERIOD_COLORS["2021-22"]
            elif period == "2023-25":
                y = base_y - 0.13
                color = PERIOD_COLORS["2023-25"]
            else:
                y = base_y
                color = "#777777"

            err_lo = row["estimate"] - row["lo"]
            err_hi = row["hi"] - row["estimate"]
            ax.errorbar(
                row["estimate"],
                y,
                xerr=[[err_lo], [err_hi]],
                fmt="o",
                color=color,
                capsize=3,
                markersize=6,
            )
            ax.annotate(
                f"{row['estimate']:+.1f}",
                (row["hi"], y),
                xytext=(4, -3),
                textcoords="offset points",
                fontsize=8,
                color=color,
            )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods[::-1])
    ax.set_xlabel("Estimated Change in UC Applicants per +10 pp FRPM Share (%, 95% CI)")
    ax.set_title("Estimated Post-Policy Change in UC Applicants by Estimator")

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=PERIOD_COLORS["2021-22"], label="2021-22 (Early Post)"),
        plt.Line2D([], [], marker="o", linestyle="", color=PERIOD_COLORS["2023-25"], label="2023-25 (Late Post)"),
        plt.Line2D([], [], marker="o", linestyle="", color="#777777", label="2019-20 (Placebo)"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_method_comparison.png", dpi=150)
    plt.close(fig)


def fig_pretrend():
    """Plot applicant event-study coefficients with an extrapolated pre-2021 linear trend."""
    ev = pd.read_csv(TABLES_DIR / "event_study.csv")
    ev = ev[ev.iloc[:, 0] == "log_applicants"][["year", "coef", "lo", "hi"]].copy()

    # add reference year 2020 at zero
    ref_row = pd.DataFrame({"year": [2020], "coef": [0.0], "lo": [0.0], "hi": [0.0]})
    ev = pd.concat([ev, ref_row], ignore_index=True).sort_values("year")
    for col in ["coef", "lo", "hi"]:
        ev[col] = ev[col] * 100.0

    pre = ev[ev["year"] < POLICY_YEAR]
    post = ev[ev["year"] >= POLICY_YEAR]
    slope, intercept = np.polyfit(pre["year"], pre["coef"], 1)

    years = np.arange(ev["year"].min(), ev["year"].max() + 1)
    trend = slope * years + intercept

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(
        years,
        trend,
        linestyle="--",
        color="#777777",
        label=f"Linear Pre-Trend, 2013-20 ({slope:+.2f} pp/yr)",
    )
    ax.errorbar(
        pre["year"],
        pre["coef"],
        yerr=[pre["coef"] - pre["lo"], pre["hi"] - pre["coef"]],
        fmt="o",
        color="#555555",
        capsize=2,
        markersize=5,
        label="Pre-Policy (2013-20)",
    )
    ax.errorbar(
        post["year"],
        post["coef"],
        yerr=[post["coef"] - post["lo"], post["hi"] - post["coef"]],
        fmt="o",
        color="#c0392b",
        capsize=2,
        markersize=5,
        label="Post-Policy (2021-25)",
    )

    # annotate 2022 deviation relative to zero vs. relative to the pre-trend
    y22 = ev.loc[ev["year"] == 2022, "coef"].iloc[0]
    t22 = slope * 2022 + intercept
    ax.annotate(
        "",
        xy=(2022.25, y22),
        xytext=(2022.25, 0),
        arrowprops={"arrowstyle": "<->", "color": "#2b6cb0"},
    )
    ax.text(
        2022.35,
        y22 / 2,
        "Deviation from 2020\n(Plain DiD)",
        fontsize=8,
        color="#2b6cb0",
        va="center",
    )
    ax.annotate(
        "",
        xy=(2021.75, y22),
        xytext=(2021.75, t22),
        arrowprops={"arrowstyle": "<->", "color": "#777777"},
    )
    ax.text(
        2020.55,
        t22 + 0.3,
        "Deviation from pre-trend\n(Trend-adjusted DiD)",
        fontsize=8,
        color="#555555",
    )

    ax.axhline(0, color="gray", linewidth=0.6)
    ax.axvline(POLICY_YEAR - 0.5, color="black", linestyle=":", linewidth=1)
    ax.set_xlabel("Entering Fall Term (Reference Year: 2020)")
    ax.set_ylabel("Estimated Effect on Log Applicants\nper +10 pp FRPM Share (%)")
    ax.set_title("Event-Study Estimates for Log UC Applicants with Linear Pre-Trend")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_pretrend_applicants.png", dpi=150)
    plt.close(fig)


def fig_admit_rate_yield():
    """Plot admission rate and yield rate by FRPM quartile before and after 2021."""
    pipe = pd.read_csv(TABLES_DIR / "pipeline_by_quartile.csv")
    quartiles = list(QUARTILE_LABELS.keys())
    periods = [("2017-20", "#b0b0b0"), ("2021-25", "#2b6cb0")]
    x = np.arange(len(quartiles))
    width = 0.38

    panels = [
        ("admit_rate_%", "Panel A: Admission Rate (Admits / Applicants)"),
        ("yield_%", "Panel B: Yield Rate (Enrollees / Admits)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (col, title) in zip(axes, panels):
        for k, (period, color) in enumerate(periods):
            vals = []
            for q in quartiles:
                val = pipe.loc[(pipe["quartile"] == q) & (pipe["period"] == period), col].iloc[0]
                vals.append(val)
            bars = ax.bar(x + (k - 0.5) * width, vals, width, color=color, label=period)
            ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)

        ax.set_xticks(x)
        ax.set_xticklabels([QUARTILE_LABELS[q] for q in quartiles])
        ax.set_title(title)
        ax.set_xlabel("High School FRPM Share Quartile")

    axes[0].set_ylabel("Rate (%)")
    axes[0].set_ylim(0, 95)
    axes[0].legend(title="Entering Cohort", fontsize=8, ncol=2, loc="upper left")
    fig.suptitle("UC Admission Rate and Yield by High School FRPM Quartile (2017-20 vs. 2021-25)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_admit_rate_yield.png", dpi=150)
    plt.close(fig)


def weighted_mean_ci(values, weights):
    """Compute weighted mean and 95% confidence interval using Kish effective sample size."""
    mean = np.average(values, weights=weights)
    var = np.average((values - mean) ** 2, weights=weights)
    n_eff = (weights.sum() ** 2) / (weights ** 2).sum()
    margin = 1.96 * np.sqrt(var / n_eff)
    return mean, mean - margin, mean + margin


def fig_ml_binned(n_bins=10):
    """Plot mean-centered ML school effects across FRPM deciles."""
    eff = pd.read_csv(TABLES_DIR / "ml_school_effects.csv", dtype={"cds": str})
    eff = eff.dropna(subset=["frpm_pct", "apps"]).copy()
    eff["bin"] = pd.qcut(eff["frpm_pct"], n_bins, labels=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    series = [
        ("effect_early", "2021-22", -0.4),
        ("effect_late", "2023-25", 0.4),
    ]

    for col, period, shift in series:
        sub = eff.dropna(subset=[col]).copy()
        # subtract statewide weighted mean so the curve reflects relative differences across schools
        state_avg = np.average(sub[col], weights=sub["apps"])
        sub["centered"] = sub[col] - state_avg

        xs, means, los, his = [], [], [], []
        for _, grp in sub.groupby("bin"):
            mean, lo, hi = weighted_mean_ci(grp["centered"].to_numpy(), grp["apps"].to_numpy())
            xs.append(100.0 * grp["frpm_pct"].median())
            means.append(100.0 * mean)
            los.append(100.0 * lo)
            his.append(100.0 * hi)

        xs = np.array(xs)
        means = np.array(means)
        los = np.array(los)
        his = np.array(his)

        ax.errorbar(
            xs + shift,
            means,
            yerr=[means - los, his - means],
            fmt="o-",
            capsize=2,
            color=PERIOD_COLORS[period],
            label=period,
            markersize=5,
            linewidth=1,
        )

    ax.axhline(0, color="gray", linewidth=0.6)
    ax.set_xlabel("High School FRPM Share (Decile Median, %)")
    ax.set_ylabel("Mean-Centered Counterfactual Effect\n(Log Points x 100, 95% CI)")
    ax.set_title("Binned Counterfactual Applicant Effects Across FRPM Deciles")
    ax.legend(title="Post-Policy Period", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_ml_effects_binned.png", dpi=150)
    plt.close(fig)


def map_images():
    """Render static PNG snapshots of the statewide and Los Angeles Folium map views."""
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options

    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--window-size=900,1000")
    driver = webdriver.Chrome(options=options)
    try:
        driver.get(MAP_PATH.resolve().as_uri())

        # hide layer controls and set statewide view
        driver.execute_script(
            "document.querySelector('.leaflet-control-layers').style.display = 'none';"
            "var id = document.querySelector('.folium-map').id;"
            "window[id].options.zoomSnap = 0.1;"
            "window[id].setView([37.25, -119.5], 6.4);"
        )
        time.sleep(4)
        driver.save_screenshot(str(FIGURES_DIR / "fig8_map_california.png"))

        # zoom into the Los Angeles metro area
        driver.execute_script(
            "var id = document.querySelector('.folium-map').id;"
            "window[id].setView([33.98, -118.2], 10);"
        )
        time.sleep(4)
        driver.save_screenshot(str(FIGURES_DIR / "fig9_map_los_angeles.png"))
    finally:
        driver.quit()


def main():
    parser = argparse.ArgumentParser(description="Generate additional analysis figures and summary table.")
    parser.add_argument("--skip-maps", action="store_true", help="Skip Selenium map screenshots")
    args = parser.parse_args()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    table = method_comparison()
    print(table[["method", "period", "estimate", "lo", "hi", "p"]].round(2).to_string(index=False))

    fig_method_comparison(table)
    fig_pretrend()
    fig_admit_rate_yield()
    fig_ml_binned()
    if not args.skip_maps:
        map_images()

    print(f"Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()

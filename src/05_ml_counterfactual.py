"""Estimate counterfactual UC applicant growth per school using pre-policy ML models."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_DIR / "data" / "uc_sat.sqlite"
TABLES_DIR = PROJECT_DIR / "output" / "tables"
FIGURES_DIR = PROJECT_DIR / "output" / "figures"

SEED = 141

# (base years, target years, min years required in base/target)
TRAIN = (range(2013, 2017), range(2017, 2021), (3, 3))
EARLY = (range(2017, 2021), [2021, 2022], (3, 2))
LATE = (range(2017, 2021), range(2023, 2026), (3, 2))
PLACEBO_TRAIN = ([2013, 2014], [2015, 2016], (2, 2))
PLACEBO_TEST = ([2017, 2018], [2019, 2020], (2, 2))

NUMERIC_FEATURES = [
    "log_apps",
    "trend",
    "admit_rate",
    "yield",
    "hisp_share",
    "frpm_pct",
    "log_enroll",
    "charter",
    "magnet",
    "latitude",
    "longitude",
]
CATEGORICAL_FEATURES = ["county"]


def load_data():
    """Load the school-year panel and school-level metadata from SQLite."""
    con = sqlite3.connect(DB_PATH)
    try:
        panel = pd.read_sql("SELECT * FROM panel", con)
        extra = pd.read_sql("SELECT cds, latitude, longitude, magnet FROM cde_schools", con)
    finally:
        con.close()

    # UC suppresses counts below 5, so impute missing Hispanic counts at 2
    panel["hisp"] = panel["hispanic_applicants"].fillna(2)

    cols = ["school", "frpm_pct", "enrollment", "charter", "county"]
    schools = panel.groupby("cds")[cols].first().join(extra.set_index("cds"))
    schools["log_enroll"] = np.log(schools["enrollment"])
    schools["charter"] = (schools["charter"] == "Yes").astype(int)
    schools["magnet"] = (schools["magnet"] == "Y").astype(int)
    return panel, schools


def summarize_window(panel, years):
    """Aggregate school-level counts, rates, and applicant trend over a year window."""
    sub = panel[panel["fall_term"].isin(years)]
    mid = float(np.mean(list(years)))

    rows = []
    for cds, grp in sub.groupby("cds"):
        total_apps = grp["applicants"].sum()
        total_admits = grp["admits"].sum()
        total_enr = grp["enrollees"].sum()
        total_hisp = grp["hisp"].sum()

        if grp["fall_term"].nunique() >= 2:
            x = grp["fall_term"].to_numpy(dtype=float)
            y = np.log(grp["applicants"].clip(lower=1).to_numpy(dtype=float))
            trend = float(np.polyfit(x, y, 1)[0])
        else:
            trend = np.nan

        rows.append({
            "cds": cds,
            "n_years": grp["fall_term"].nunique(),
            "apps": grp["applicants"].mean(),
            "admit_rate": total_admits / total_apps if total_apps > 0 else np.nan,
            "yield": total_enr / total_admits if total_admits > 0 else np.nan,
            "hisp_share": total_hisp / total_apps if total_apps > 0 else np.nan,
            "trend": trend,
            "mid": mid,
        })

    return pd.DataFrame(rows).set_index("cds")


def make_dataset(panel, schools, base_years, target_years, min_years):
    """Build school-level features from base_years and annualized log-change to target_years."""
    min_base, min_target = min_years
    base = summarize_window(panel, base_years)
    target = summarize_window(panel, target_years)

    base = base[base["n_years"] >= min_base]
    target = target[target["n_years"] >= min_target]

    common = base.index.intersection(target.index)
    df = base.loc[common].join(schools, how="inner")

    target_apps = target.loc[df.index, "apps"]
    valid = (df["apps"] > 0) & (target_apps > 0)
    df = df[valid].copy()
    target_apps = target_apps[valid]

    df["log_apps"] = np.log(df["apps"])
    df["gap"] = target.loc[df.index, "mid"] - df["mid"]
    # scale change per year so the same model works across different window gaps
    df["y_annual"] = (np.log(target_apps) - df["log_apps"]) / df["gap"]

    needed = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["y_annual"]
    return df.dropna(subset=needed)


# AI helped me configure the sklearn column transformers (especially sparse_output=False for HistGradientBoosting)
def build_models():
    """Return candidate Ridge and gradient boosting pipelines."""
    ridge_prep = make_column_transformer(
        (StandardScaler(), NUMERIC_FEATURES),
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    )
    ridge = make_pipeline(ridge_prep, RidgeCV(alphas=np.logspace(-2, 3, 20)))

    hgb_prep = make_column_transformer(
        ("passthrough", NUMERIC_FEATURES),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    )
    hgb = make_pipeline(hgb_prep, HistGradientBoostingRegressor(random_state=SEED))

    return {"ridge": ridge, "hgb": hgb}


def compare_models(train):
    """Run applicant-weighted 5-fold CV and return RMSE and R^2 per model."""
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = train[features]
    y = train["y_annual"].to_numpy()
    w = train["apps"].to_numpy()

    mean_y = np.average(y, weights=w)
    rmse_mean = np.sqrt(np.average((y - mean_y) ** 2, weights=w))

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name, pipe in build_models().items():
        step_name = pipe.steps[-1][0]
        preds = cross_val_predict(
            pipe, X, y, cv=cv, params={f"{step_name}__sample_weight": w}
        )
        rmse = np.sqrt(np.average((y - preds) ** 2, weights=w))
        results[name] = {
            "rmse": rmse,
            "rmse_mean_only": rmse_mean,
            "r2": 1.0 - (rmse / rmse_mean) ** 2,
        }

    return pd.DataFrame(results).T


def school_effects(model, train, test):
    """Fit model on train and compute predicted change, actual change, and residual effect."""
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    step_name = model.steps[-1][0]
    model.fit(
        train[features],
        train["y_annual"],
        **{f"{step_name}__sample_weight": train["apps"]},
    )

    out = test.copy()
    pred_annual = model.predict(out[features])
    out["pred_change"] = pred_annual * out["gap"]
    out["actual_change"] = out["y_annual"] * out["gap"]
    out["effect"] = out["actual_change"] - out["pred_change"]
    return out


def effect_slope(effects, label):
    """Regress school-level effects on low-income share (per +10 pp), weighted by applicants."""
    X = sm.add_constant(effects["frpm_pct"] * 10)
    fit = sm.WLS(effects["effect"], X, weights=effects["apps"]).fit(cov_type="HC1")
    return {
        "comparison": label,
        "pct_per_10pp_low_income": 100 * fit.params.iloc[1],
        "se": 100 * fit.bse.iloc[1],
        "p": fit.pvalues.iloc[1],
        "avg_effect_pct": 100 * np.average(effects["effect"], weights=effects["apps"]),
        "schools": len(effects),
    }


def main():
    panel, schools = load_data()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    train = make_dataset(panel, schools, *TRAIN)
    comparison = compare_models(train)
    comparison.to_csv(TABLES_DIR / "ml_model_comparison.csv")
    print(comparison.round(4))
    best = comparison["r2"].idxmax()
    print(f"Best model by CV: {best}")

    early = school_effects(build_models()[best], train, make_dataset(panel, schools, *EARLY))
    late = school_effects(build_models()[best], train, make_dataset(panel, schools, *LATE))

    placebo_train = make_dataset(panel, schools, *PLACEBO_TRAIN)
    placebo = school_effects(
        build_models()[best], placebo_train, make_dataset(panel, schools, *PLACEBO_TEST)
    )

    slopes = pd.DataFrame([
        effect_slope(early, "early years 2021-22"),
        effect_slope(late, "later years 2023-25"),
        effect_slope(placebo, "placebo 2019-20 (no policy)"),
    ])
    slopes.to_csv(TABLES_DIR / "ml_effect_slopes.csv", index=False)
    print(slopes.round(3).to_string(index=False))

    keep = ["school", "county", "frpm_pct", "latitude", "longitude", "apps", "effect"]
    per_school = early[keep].join(late[["effect"]], rsuffix="_late", how="outer")
    per_school = per_school.rename(columns={"effect": "effect_early"})
    per_school.to_csv(TABLES_DIR / "ml_school_effects.csv")


if __name__ == "__main__":
    main()
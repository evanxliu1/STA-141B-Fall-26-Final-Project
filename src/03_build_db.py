"""Link UC high school records to CDE school codes and build the SQLite database."""

import argparse
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = PROJECT_DIR / "data" / "clean"
LABELS_PATH = PROJECT_DIR / "data" / "labels" / "match_labels.csv"
DB_PATH = PROJECT_DIR / "data" / "uc_sat.sqlite"
TABLES_DIR = PROJECT_DIR / "output" / "tables"

MIN_MATCH_SCORE = 90

# TF-IDF match thresholds (0-100 scale): reward same-city matches and use a
# stricter cutoff across cities since many districts share school names
TFIDF_CITY_BONUS = 10
TFIDF_MIN_SAME_CITY = 60
TFIDF_MIN_OTHER_CITY = 90

# Common words and short forms that differ between UC and CDE school names.
# Had AI help me find the commons words and short forms that differ.
GENERIC_WORDS = re.compile(
    r"\b(HIGH|SCHOOL|SCHOOLS|SENIOR|SR|JR|JUNIOR|SECONDARY|THE|OF|AND|ACADEMY|HS|CAMPUS)\b"
)
SHORT_FORMS = [
    ("SAINT", "ST"),
    ("MOUNT", "MT"),
    ("POLYTECHNIC", "POLY"),
    ("ACAD", ""),
    ("SCHL", ""),
    ("SCHO", ""),
    ("SCH", ""),
    ("INTERNATIONAL", "INTL"),
    ("SCIENCES", "SCI"),
    ("SCIENCE", "SCI"),
    ("TECHNOLOGY", "TECH"),
    ("MEDICAL", "MED"),
    ("MATHEMATICS", "MATH"),
    ("FUNDAMENTAL", "FUND"),
    ("PREPARATORY", "PREP"),
    ("CENTER", "CTR"),
]


def normalize_school_name(name):
    """Standardize a school name so UC and CDE strings compare cleanly."""
    text = str(name).upper().replace("&", " ").replace("STREET", "ST")
    for full, short in SHORT_FORMS:
        text = re.sub(rf"\b{full}\b", short, text)
    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    text = GENERIC_WORDS.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_clean_data(include_k12=True):
    """Load the clean UC and CDE tables and filter CDE to traditional public high schools.

    With include_k12 (the default), traditional K-12 schools (e.g. Granada Hills Charter) are
    kept too, except exclusively or primarily virtual ones.
    """
    uc_schools = pd.read_csv(CLEAN_DIR / "uc_schools.csv", dtype=str)
    uc_admissions = pd.read_csv(CLEAN_DIR / "uc_admissions.csv")
    cde = pd.read_csv(
        CLEAN_DIR / "frpm1920.csv",
        dtype={"county_code": str, "district_code": str, "school_code": str},
    )
    directory = pd.read_csv(CLEAN_DIR / "cde_directory.csv", dtype={"cds": str, "zip": str})

    # County, district, and school codes joined into one CDS id.
    cde["cds"] = cde["county_code"] + cde["district_code"] + cde["school_code"]
    # Add city, location, and virtual/magnet flags from the school directory.
    cde = cde.merge(directory.drop(columns="status"), on="cds", how="left")

    # Keep comprehensive traditional high schools with at least 100 students.
    is_high_school = cde["school_type"].str.contains("High Schools", na=False)
    is_traditional = cde["ed_option"].str.strip() == "Traditional"
    is_large_enough = cde["enrollment"] >= 100
    keep = is_high_school
    if include_k12:
        is_k12 = cde["school_type"] == "K-12 Schools (Public)"
        is_virtual = cde["virtual"].isin(["F", "V"])
        keep = keep | (is_k12 & ~is_virtual)
    cde = cde[keep & is_traditional & is_large_enough].copy().reset_index(drop=True)

    return uc_schools, uc_admissions, cde


def match_schools(uc_schools, cde):
    """Fuzzy-match UC school records to CDE schools within the same county."""
    uc = uc_schools.copy()
    cde_df = cde.copy()

    uc["norm_name"] = uc["school"].map(normalize_school_name)
    cde_df["norm_name"] = cde_df["school"].map(normalize_school_name)
    uc["county_key"] = uc["county"].str.upper().str.strip()
    cde_df["county_key"] = cde_df["county"].str.upper().str.strip()

    matched_rows = []
    # Compare each UC school only with CDE schools in the same county.
    for county, uc_group in uc.groupby("county_key"):
        candidates = cde_df[cde_df["county_key"] == county]
        if candidates.empty:
            continue

        choice_map = dict(zip(candidates.index, candidates["norm_name"]))

        for _, row in uc_group.iterrows():
            uc_key = row["norm_name"]
            best = process.extractOne(uc_key, choice_map, scorer=fuzz.token_sort_ratio)
            if best is None:
                continue

            _, score, cde_idx = best
            method = "token_sort"

            # UC often truncates long school names around 30 chars, so allow a strict prefix fallback.
            # AI helped me improve this section below (had difficulty with the truncation logic)
            if score < MIN_MATCH_SCORE and len(str(row["school"])) >= 28 and len(uc_key) >= 8:
                partial = process.extractOne(uc_key, choice_map, scorer=fuzz.partial_ratio)
                if partial is not None and partial[1] >= 95:
                    cand_key = candidates.at[partial[2], "norm_name"]
                    if len(cand_key) >= len(uc_key) - 2 and cand_key.split()[:2] == uc_key.split()[:2]:
                        _, score, cde_idx = partial
                        method = "prefix"

            matched_rows.append(
                {
                    "uc_id": row["uc_id"],
                    "cds": candidates.at[cde_idx, "cds"],
                    "score": score,
                    "method": method,
                    "uc_name": row["school"],
                    "cde_name": candidates.at[cde_idx, "school"],
                    "county": county,
                }
            )

    crosswalk = pd.DataFrame(matched_rows)
    # Keep matches that score at least 90.
    crosswalk = crosswalk[crosswalk["score"] >= MIN_MATCH_SCORE].copy()

    # If multiple UC records map to one CDE school, keep the top score and drop exact ties.
    best_per_cds = crosswalk.groupby("cds")["score"].transform("max")
    crosswalk = crosswalk[crosswalk["score"] == best_per_cds]
    crosswalk = crosswalk[~crosswalk["cds"].duplicated(keep=False)].copy()
    return crosswalk.reset_index(drop=True)


# asked AI to help me stucture the tfidf similarity and matching functions below, as I was having trouble with the logic
def tfidf_similarity(uc_names, cde_names):
    """Compute 0-100 char n-gram TF-IDF cosine similarity between UC and CDE names."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    vec.fit(pd.concat([uc_names, cde_names]))
    uc_mat = vec.transform(uc_names)
    cde_mat = vec.transform(cde_names)
    return (uc_mat @ cde_mat.T).toarray() * 100


def match_schools_tfidf(uc_schools, cde):
    """One-to-one within-county school matching using TF-IDF similarity and city bonuses."""
    uc = uc_schools.reset_index(drop=True).copy()
    cde_df = cde.reset_index(drop=True).copy()

    uc["norm_name"] = uc["school"].map(normalize_school_name)
    cde_df["norm_name"] = cde_df["school"].map(normalize_school_name)
    sim = tfidf_similarity(uc["norm_name"], cde_df["norm_name"])

    uc_county = uc["county"].fillna("").str.upper().str.strip()
    cde_county = cde_df["county"].fillna("").str.upper().str.strip()
    uc_city = uc["city"].fillna("").str.upper().str.strip()
    cde_city = cde_df["city"].fillna("").str.upper().str.strip()

    matched_rows = []
    for county in sorted(uc_county.unique()):
        uc_idx = np.flatnonzero(uc_county == county)
        cde_idx = np.flatnonzero(cde_county == county)
        if len(cde_idx) == 0:
            continue

        scores = sim[np.ix_(uc_idx, cde_idx)].copy()
        uc_c = uc_city.iloc[uc_idx].to_numpy()[:, None]
        cde_c = cde_city.iloc[cde_idx].to_numpy()[None, :]

        same_city = (uc_c == cde_c) & (cde_c != "")
        no_city = cde_c == ""
        bonus = np.where(same_city, TFIDF_CITY_BONUS, np.where(no_city, TFIDF_CITY_BONUS / 2, 0.0))

        # maximize total similarity across 1-to-1 pairs in the county
        rows, cols = linear_sum_assignment(scores + bonus, maximize=True)

        for r, c in zip(rows, cols):
            i, j = uc_idx[r], cde_idx[c]
            score = sim[i, j]
            city_match = same_city[r, c] or no_city[0, c]

            if city_match and score >= TFIDF_MIN_SAME_CITY:
                method = "tfidf_city"
            elif score >= TFIDF_MIN_OTHER_CITY:
                method = "tfidf_other_city"
            else:
                continue

            matched_rows.append({
                "uc_id": uc.at[i, "uc_id"],
                "cds": cde_df.at[j, "cds"],
                "score": round(float(score), 1),
                "method": method,
                "uc_name": uc.at[i, "school"],
                "cde_name": cde_df.at[j, "school"],
                "county": county,
            })

    return pd.DataFrame(matched_rows)


def label_groups(uc_schools, cde, fuzzy_xw, tfidf_xw):
    """Tag each UC school by matcher agreement and attach a candidate CDE school."""
    pairs = uc_schools[["uc_id", "school", "city", "county"]].copy()
    pairs["uc_id"] = pairs["uc_id"].astype(int)

    fuzzy_picks = fuzzy_xw[["uc_id", "cds"]].rename(columns={"cds": "fuzzy_cds"})
    fuzzy_picks["uc_id"] = fuzzy_picks["uc_id"].astype(int)
    tfidf_picks = tfidf_xw[["uc_id", "cds"]].rename(columns={"cds": "tfidf_cds"})
    tfidf_picks["uc_id"] = tfidf_picks["uc_id"].astype(int)

    pairs = pairs.merge(fuzzy_picks, on="uc_id", how="left")
    pairs = pairs.merge(tfidf_picks, on="uc_id", how="left")

    pairs["group"] = "fuzzy_only"
    pairs.loc[pairs["fuzzy_cds"].isna() & pairs["tfidf_cds"].isna(), "group"] = "neither"
    pairs.loc[pairs["tfidf_cds"].notna(), "group"] = "tfidf_only"
    both_same = pairs["fuzzy_cds"].notna() & (pairs["fuzzy_cds"] == pairs["tfidf_cds"])
    pairs.loc[both_same, "group"] = "agree"

    pairs["cds"] = pairs["tfidf_cds"].fillna(pairs["fuzzy_cds"])

    # fill unmatched schools with the closest same-county CDE school for review
    cde_df = cde.reset_index(drop=True)
    sim = tfidf_similarity(
        pairs["school"].map(normalize_school_name),
        cde_df["school"].map(normalize_school_name),
    )
    uc_counties = pairs["county"].fillna("").str.upper().to_numpy()[:, None]
    cde_counties = cde_df["county"].fillna("").str.upper().to_numpy()[None, :]
    sim[uc_counties != cde_counties] = -1

    best_cde = cde_df["cds"].to_numpy()[sim.argmax(axis=1)]
    missing_cds = pairs["cds"].isna()
    pairs.loc[missing_cds, "cds"] = best_cde[missing_cds]
    return pairs


def make_label_sheet(pairs, cde, sizes=None, seed=141):
    """Write a shuffled sample of UC-CDE pairs for blind manual labeling."""
    if sizes is None:
        sizes = {"agree": 20, "tfidf_only": 30, "neither": 10, "fuzzy_only": 5}

    samples = []
    for group, n in sizes.items():
        pool = pairs[pairs["group"] == group]
        if len(pool) > 0:
            samples.append(pool.sample(min(n, len(pool)), random_state=seed))

    sample = pd.concat(samples, ignore_index=True)
    sample = sample.sample(frac=1, random_state=seed).reset_index(drop=True)
    sample["pair_id"] = np.arange(1, len(sample) + 1)

    cde_info = cde[["cds", "school", "city", "district"]].rename(
        columns={"school": "cde_name", "city": "cde_city", "district": "cde_district"}
    )
    sheet = sample.rename(columns={"school": "uc_name", "city": "uc_city"})
    sheet = sheet.merge(cde_info, on="cds", how="left")
    sheet["same_school"] = ""
    sheet = sheet.sort_values("pair_id")

    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    cols = ["pair_id", "uc_name", "uc_city", "county", "cde_name", "cde_city", "cde_district", "same_school"]
    sheet[cols].to_csv(LABELS_PATH, index=False)

    # save group labels separately so manual review stays blind
    key_path = LABELS_PATH.with_name("match_label_key.csv")
    sheet[["pair_id", "uc_id", "cds", "group"]].to_csv(key_path, index=False)
    print(f"Wrote {len(sheet)} pairs to {LABELS_PATH}")


# AI helped me structure the stratified precision scaling across the labeled matcher groups
def evaluate_matchers(pairs):
    """Estimate precision and missed matches for each matcher from hand-labeled pairs."""
    key_path = LABELS_PATH.with_name("match_label_key.csv")
    if not LABELS_PATH.exists() or not key_path.exists():
        return None

    labels_df = pd.read_csv(LABELS_PATH)
    key_df = pd.read_csv(key_path, dtype={"cds": str})
    labels = labels_df.merge(key_df, on="pair_id")

    ans = labels["same_school"].astype(str).str.strip().str.lower().str[0]
    labels = labels[ans.isin(["y", "n"])].copy()
    labels["is_match"] = ans[ans.isin(["y", "n"])] == "y"

    if labels.empty:
        print("Label sheet exists but has no filled labels yet.")
        return None

    group_sizes = pairs["group"].value_counts()
    group_stats = labels.groupby("group")["is_match"].agg(labeled="size", accuracy="mean")
    group_stats["records"] = group_sizes.reindex(group_stats.index)
    group_stats["est_correct"] = group_stats["accuracy"] * group_stats["records"]

    rows = []
    for matcher, groups in [("fuzzy", ["agree", "fuzzy_only"]), ("tfidf", ["agree", "tfidf_only"])]:
        matched = sum(group_sizes.get(g, 0) for g in groups)
        present = [g for g in groups if g in group_stats.index]
        est_correct = sum(group_stats.loc[g, "est_correct"] for g in present)
        labeled_records = sum(group_stats.loc[g, "records"] for g in present)
        prec = est_correct / labeled_records if labeled_records > 0 else np.nan

        rows.append({
            "matcher": matcher,
            "matched": matched,
            "est_precision": prec,
            "est_correct_matches": est_correct,
        })

    missed = group_stats.loc["neither", "est_correct"] if "neither" in group_stats.index else 0.0
    result = pd.DataFrame(rows)
    result["est_real_matches_missed_by_both"] = missed
    result["labeled_pairs"] = len(labels)
    return result.round(3)


def build_database(uc_schools, uc_admissions, cde, crosswalk):
    """Write all tables, indexes, and the joined panel view into SQLite."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)

    uc_tbl = uc_schools.copy()
    adm_tbl = uc_admissions.copy()
    xw_tbl = crosswalk.copy()
    uc_tbl["uc_id"] = uc_tbl["uc_id"].astype(int)
    adm_tbl["uc_id"] = adm_tbl["uc_id"].astype(int)
    xw_tbl["uc_id"] = xw_tbl["uc_id"].astype(int)

    uc_tbl.to_sql("uc_schools", con, if_exists="replace", index=False)
    adm_tbl.to_sql("uc_admissions", con, if_exists="replace", index=False)
    cde.to_sql("cde_schools", con, if_exists="replace", index=False)
    xw_tbl.to_sql("crosswalk", con, if_exists="replace", index=False)

    con.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_uc_adm ON uc_admissions(uc_id, fall_term);
        CREATE INDEX IF NOT EXISTS idx_xw_uc ON crosswalk(uc_id);
        CREATE INDEX IF NOT EXISTS idx_cde_cds ON cde_schools(cds);

        DROP VIEW IF EXISTS panel;
        CREATE VIEW panel AS
        SELECT
            a.fall_term,
            x.cds,
            s.school,
            s.county,
            s.charter,
            s.enrollment,
            s.frpm_pct,
            SUM(a.applicants) AS applicants,
            SUM(a.admits) AS admits,
            SUM(a.enrollees) AS enrollees,
            SUM(a.hispanic_applicants) AS hispanic_applicants,
            SUM(a.black_applicants) AS black_applicants
        FROM uc_admissions a
        JOIN crosswalk x ON x.uc_id = a.uc_id
        JOIN cde_schools s ON s.cds = x.cds
        GROUP BY a.fall_term, x.cds;
        """
    )
    return con


def main():
    parser = argparse.ArgumentParser(description="Link UC and CDE schools and build the SQLite database.")
    parser.add_argument("--matcher", choices=["fuzzy", "tfidf"], default="tfidf", help="School name matcher")
    parser.add_argument(
        "--high-schools-only", dest="include_k12", action="store_false",
        help="Drop traditional K-12 schools (the original setup)",
    )
    parser.add_argument("--make-label-sheet", action="store_true", help="Write a sample of pairs to label by hand")
    args = parser.parse_args()

    uc_schools, uc_admissions, cde = load_clean_data(include_k12=args.include_k12)
    fuzzy_xw = match_schools(uc_schools, cde)
    tfidf_xw = match_schools_tfidf(uc_schools, cde)
    crosswalk = tfidf_xw if args.matcher == "tfidf" else fuzzy_xw
    print(f"Matcher: {args.matcher} | K-12 schools included: {args.include_k12}")

    # Compare the two matchers, using hand labels when they exist.
    pairs = label_groups(uc_schools, cde, fuzzy_xw, tfidf_xw)
    if args.make_label_sheet:
        make_label_sheet(pairs, cde)
    evaluation = evaluate_matchers(pairs)
    if evaluation is not None:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        evaluation.to_csv(TABLES_DIR / "matcher_evaluation.csv", index=False)
        print(evaluation.to_string(index=False))
    con = build_database(uc_schools, uc_admissions, cde, crosswalk)

    try:
        total_apps = uc_admissions["applicants"].sum()
        linked_apps = pd.read_sql("SELECT SUM(applicants) AS total FROM panel", con)["total"].iloc[0]
    finally:
        con.close()

    print(
        f"UC schools: {len(uc_schools):,} | CDE high schools: {len(cde):,} | "
        f"Matched: {len(crosswalk):,}"
    )
    print(f"Share of UC applicants linked to CDE: {linked_apps / total_apps:.1%}")
    print(crosswalk["method"].value_counts().to_string())

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    # Lowest 50 scores, for a quick look at weak matches.
    review = crosswalk.nsmallest(50, "score")
    review.to_csv(TABLES_DIR / "crosswalk_review.csv", index=False)

    # save overall match stats and counts by matching method
    summary = {
        "uc_schools": len(uc_schools),
        "cde_high_schools": len(cde),
        "matched_schools": len(crosswalk),
        "share_of_uc_applicants_linked": round(linked_apps / total_apps, 4),
    }
    for method, count in crosswalk["method"].value_counts().items():
        summary[f"method_{method}"] = count

    match_summary = pd.DataFrame(summary.items(), columns=["metric", "value"])
    match_summary.to_csv(TABLES_DIR / "match_summary.csv", index=False)

    # rank unmatched UC schools by total applicants to prioritize manual review
    apps_per_school = uc_admissions.groupby("uc_id")["applicants"].sum()
    uc_ids = uc_schools["uc_id"].astype(int)
    matched_ids = set(crosswalk["uc_id"].astype(int))
    missing = ~uc_ids.isin(matched_ids)

    unmatched = uc_schools[missing].copy()
    unmatched["total_applicants_2013_2025"] = uc_ids[missing].map(apps_per_school)
    unmatched = unmatched.sort_values("total_applicants_2013_2025", ascending=False)
    unmatched.to_csv(TABLES_DIR / "unmatched_uc_schools.csv", index=False)

    print(f"Unmatched UC schools: {len(unmatched):,}")
    print(f"Database saved to {DB_PATH}")


if __name__ == "__main__":
    main()

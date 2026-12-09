"""Link UC high school records to CDE school codes and build the SQLite database."""

import re
import sqlite3
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

PROJECT_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = PROJECT_DIR / "data" / "clean"
DB_PATH = PROJECT_DIR / "data" / "uc_sat.sqlite"
TABLES_DIR = PROJECT_DIR / "output" / "tables"

MIN_MATCH_SCORE = 90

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


def load_clean_data():
    """Load the clean UC and CDE tables and filter CDE to traditional public high schools."""
    uc_schools = pd.read_csv(CLEAN_DIR / "uc_schools.csv", dtype=str)
    uc_admissions = pd.read_csv(CLEAN_DIR / "uc_admissions.csv")
    cde = pd.read_csv(
        CLEAN_DIR / "frpm1920.csv",
        dtype={"county_code": str, "district_code": str, "school_code": str},
    )

    # County, district, and school codes joined into one CDS id.
    cde["cds"] = cde["county_code"] + cde["district_code"] + cde["school_code"]

    # Keep comprehensive traditional high schools with at least 100 students.
    is_high_school = cde["school_type"].str.contains("High Schools", na=False)
    is_traditional = cde["ed_option"].str.strip() == "Traditional"
    is_large_enough = cde["enrollment"] >= 100
    cde = cde[is_high_school & is_traditional & is_large_enough].copy().reset_index(drop=True)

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
    uc_schools, uc_admissions, cde = load_clean_data()
    crosswalk = match_schools(uc_schools, cde)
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

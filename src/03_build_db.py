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
    text = str(name).upper().replace("&", " AND ").replace("STREET", "ST")
    for full, short in SHORT_FORMS:
        text = re.sub(rf"\b{full}\b", short, text)
    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    text = GENERIC_WORDS.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_clean_data():
    """Load the clean UC and CDE tables and filter CDE to traditional public high schools."""
    uc_schools = pd.read_csv(CLEAN_DIR / "uc_schools.csv", dtype=str)
    uc_admissions = pd.read_csv(CLEAN_DIR / "uc_admissions.csv")
    cde = pd.read_csv(CLEAN_DIR / "frpm1920.csv", dtype=str)

    cde["cds"] = (
        cde["county_code"].str.zfill(2)
        + cde["district_code"].str.zfill(5)
        + cde["school_code"].str.zfill(7)
    )
    cde["enrollment"] = pd.to_numeric(cde["enrollment"], errors="coerce")
    cde["frpm_pct"] = pd.to_numeric(cde["frpm_pct"], errors="coerce")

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
    crosswalk = crosswalk[crosswalk["score"] >= MIN_MATCH_SCORE].copy()

    # If multiple UC records map to one CDE school, keep the top score and drop exact ties.
    best_per_cds = crosswalk.groupby("cds")["score"].transform("max")
    crosswalk = crosswalk[crosswalk["score"] == best_per_cds]
    crosswalk = crosswalk[~crosswalk["cds"].duplicated(keep=False)].copy()
    return crosswalk.reset_index(drop=True)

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

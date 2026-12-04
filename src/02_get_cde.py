"""Download and clean CDE Free or Reduced-Price Meal (FRPM) school poverty files."""

import argparse
from pathlib import Path

import pandas as pd
import requests

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
CLEAN_DIR = PROJECT_DIR / "data" / "clean"

CDE_URL_TEMPLATE = "https://www.cde.ca.gov/ds/ad/documents/frpm{}.xlsx"

# Match CDE spreadsheet headers by prefix since labels vary slightly across years.
HEADER_PREFIXES = {
    "County Code": "county_code",
    "District Code": "district_code",
    "School Code": "school_code",
    "County Name": "county",
    "District Name": "district",
    "School Name": "school",
    "School Type": "school_type",
    "Educational Option Type": "ed_option",
    "NSLP Provision Status": "nslp_status",
    "Charter School (Y/N)": "charter",
    "Low Grade": "low_grade",
    "High Grade": "high_grade",
    "Enrollment (K-12)": "enrollment",
    "Percent (%) Eligible FRPM (K-12)": "frpm_pct",
}


def download_frpm(year_code):
    """Fetch the CDE Excel workbook for a school year unless it already exists locally."""
    out_path = RAW_DIR / f"frpm{year_code}.xlsx"
    if out_path.exists():
        print(f"Found local copy: {out_path.name}")
        return out_path

    url = CDE_URL_TEMPLATE.format(year_code)
    headers = {"User-Agent": "Mozilla/5.0 (STA 141B project)"}
    resp = requests.get(url, headers=headers, timeout=60)

    # Valid xlsx files start with the zip signature PK.
    if resp.status_code != 200 or not resp.content.startswith(b"PK"):
        raise SystemExit(
            f"Could not download {url} (HTTP {resp.status_code}). "
            f"Download it in a browser and save to {out_path}."
        )

    out_path.write_bytes(resp.content)
    print(f"Downloaded {out_path.name}")
    return out_path

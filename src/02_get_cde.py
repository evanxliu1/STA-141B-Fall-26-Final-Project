"""Download and clean CDE Free or Reduced-Price Meal (FRPM) school low-income share files."""

import argparse
from pathlib import Path

import pandas as pd
import requests

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
CLEAN_DIR = PROJECT_DIR / "data" / "clean"

CDE_URL_TEMPLATE = "https://www.cde.ca.gov/ds/ad/documents/frpm{}.xlsx"
DIRECTORY_URL = "https://www.cde.ca.gov/schooldirectory/report?rid=dl1&tp=txt"

# Directory columns kept, renamed to simple names.
DIRECTORY_COLUMNS = {
    "CDSCode": "cds",
    "StatusType": "status",
    "City": "city",
    "Zip": "zip",
    "Latitude": "latitude",
    "Longitude": "longitude",
    "Virtual": "virtual",  # F = exclusively virtual, V = primarily virtual
    "Magnet": "magnet",
}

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
    """Fetch the CDE Excel workbook for a school year."""
    out_path = RAW_DIR / f"frpm{year_code}.xlsx"
    # Use the saved file when it is already there.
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


def clean_frpm(xlsx_path):
    """Read the school-level FRPM sheet and keep grade-12 schools."""
    workbook = pd.ExcelFile(xlsx_path)
    target_sheet = None
    for name in workbook.sheet_names:
        if "School-Level" in name:
            target_sheet = name
            break
    if target_sheet is None:
        raise ValueError(f"No School-Level sheet found in {xlsx_path.name}")

    df = pd.read_excel(
        xlsx_path,
        sheet_name=target_sheet,
        header=1,
        dtype=str,
        keep_default_na=False,
        na_values=[""],
    )

    # Collapse line breaks and extra spaces in Excel column headers.
    df.columns = [" ".join(str(col).split()) for col in df.columns]

    rename_map = {}
    for prefix, clean_name in HEADER_PREFIXES.items():
        for col in df.columns:
            if col.startswith(prefix):
                rename_map[col] = clean_name
                break

    df = df.rename(columns=rename_map)[list(rename_map.values())]
    # High schools are the rows that go through grade 12.
    df = df[df["school_code"].notna() & (df["high_grade"] == "12")].copy()

    df["enrollment"] = pd.to_numeric(df["enrollment"], errors="coerce")
    df["frpm_pct"] = pd.to_numeric(df["frpm_pct"], errors="coerce")
    # Pad so CDS code is 14 digits.
    df["county_code"] = df["county_code"].str.zfill(2)
    df["district_code"] = df["district_code"].str.zfill(5)
    df["school_code"] = df["school_code"].str.zfill(7)
    return df.reset_index(drop=True)


def download_directory():
    """Fetch the CDE public schools directory file."""
    out_path = RAW_DIR / "pubschls.txt"
    if out_path.exists():
        print(f"Found local copy: {out_path.name}")
        return out_path

    headers = {"User-Agent": "Mozilla/5.0 (STA 141B project)"}
    resp = requests.get(DIRECTORY_URL, headers=headers, timeout=120)

    # check for header text in case CDE returns an HTML block page instead of the TSV
    if resp.status_code != 200 or not resp.content.startswith(b"CDSCode"):
        raise SystemExit(
            f"Failed to download {DIRECTORY_URL} (HTTP {resp.status_code}). "
            f"Download it manually and save to {out_path}."
        )

    out_path.write_bytes(resp.content)
    print(f"Downloaded {out_path.name}")
    return out_path


def clean_directory(txt_path):
    """Read the CDE directory TSV and keep location and school-flag columns."""
    df = pd.read_csv(
        txt_path, sep="\t", dtype=str, na_values=["No Data"], keep_default_na=False
    )
    df = df.rename(columns=DIRECTORY_COLUMNS)[list(DIRECTORY_COLUMNS.values())]
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    return df.drop_duplicates(subset="cds").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Download and clean CDE FRPM school low-income share data.")
    parser.add_argument("--years", nargs="+", default=["1920"], help="School year codes like 1920")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    for year_code in args.years:
        raw_path = download_frpm(year_code)
        cleaned = clean_frpm(raw_path)
        out_csv = CLEAN_DIR / f"frpm{year_code}.csv"
        cleaned.to_csv(out_csv, index=False)
        print(f"Saved {len(cleaned):,} grade-12 schools to {out_csv}")

    # school directory: city, latitude/longitude, and virtual/magnet flags for every school
    directory = clean_directory(download_directory())
    directory.to_csv(CLEAN_DIR / "cde_directory.csv", index=False)
    print(f"Saved {len(directory):,} schools to {CLEAN_DIR / 'cde_directory.csv'}")


if __name__ == "__main__":
    main()

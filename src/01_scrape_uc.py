"""Scrape UC freshman admissions by California high school from the Tableau dashboard."""

# import libraries
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

# data sources URLs
UC_URL = "https://www.universityofcalifornia.edu/about-us/information-center/admissions-source-school"
SHEET_NAME = "FR Eth by Yr"

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
CLEAN_DIR = PROJECT_DIR / "data" / "clean"

# Map Tableau column names to simple output names.
COLUMN_MAP = {
    "Calculation1": "uc_key",
    "School": "school",
    "City": "city",
    "County/State/ Country": "county",
    "uad_uc_ethn_7_cat": "ethnicity",
    "Count": "measure",
    "SUM(Pivot Field Values)": "value",
}

# JavaScript run inside the page to filter by fall term and pull summary data.
# AI helped me improve this section below (not super familiar with javascript)
FETCH_YEAR_JS = """
const [sheetName, year, callback] = arguments;
(async () => {
  const viz = document.querySelector('tableau-viz');
  for (let i = 0; i < 60 && !viz.workbook; i++) {
    await new Promise(resolve => setTimeout(resolve, 500));
  }
  let active = viz.workbook.activeSheet;
  if (active.name !== sheetName) {
    active = await viz.workbook.activateSheetAsync(sheetName);
  }
  const worksheet = active.worksheets[0];
  await worksheet.applyFilterAsync('Fall Term', [String(year)], 'replace');
  const reader = await worksheet.getSummaryDataReaderAsync();
  const table = await reader.getAllPagesAsync();
  await reader.releaseAsync();

  const columns = table.columns.map(col => col.fieldName);
  const rows = table.data.map(row => row.map(cell => cell.formattedValue));
  callback(JSON.stringify({ columns, rows }));
})().catch(err => callback(JSON.stringify({ error: String(err) })));
"""


def start_browser(headless=True):
    """Launch Chrome with Selenium and return the driver."""
    options = Options()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--window-size=1400,1000")
    driver = webdriver.Chrome(options=options)
    driver.set_script_timeout(180)
    return driver


def scrape_uc_years(start_year, end_year, headless=True):
    """Pull UC admissions data for each fall term from start_year to end_year."""
    driver = start_browser(headless=headless)
    yearly_tables = []

    try:
        driver.get(UC_URL)
        WebDriverWait(driver, 60).until(
            EC.presence_of_element_located((By.TAG_NAME, "tableau-viz"))
        )
        # Give the Tableau embed a few seconds to finish initializing.
        time.sleep(5)

        for year in range(start_year, end_year + 1):
            raw_json = driver.execute_async_script(FETCH_YEAR_JS, SHEET_NAME, year)
            payload = json.loads(raw_json)
            if "error" in payload:
                raise RuntimeError(f"Failed on fall {year}: {payload['error']}")

            df = pd.DataFrame(payload["rows"], columns=payload["columns"])
            df = df.rename(columns=COLUMN_MAP)
            df = df[list(COLUMN_MAP.values())].copy()
            df.insert(0, "fall_term", year)
            yearly_tables.append(df)

            print(f"Pulled fall {year}: {len(df):,} rows")
            time.sleep(1)
    finally:
        driver.quit()

    return pd.concat(yearly_tables, ignore_index=True)


def tidy_uc_data(raw_df):
    """Split long Tableau rows into a school lookup table and a school-year admissions table."""
    df = raw_df.copy()
    # Tableau sends counts as text, sometimes with commas.
    df["value"] = pd.to_numeric(df["value"].astype(str).str.replace(",", "", regex=False), errors="coerce")

    schools = (
        df[["uc_key", "school", "city", "county"]]
        .drop_duplicates(subset="uc_key")
        .reset_index(drop=True)
    )
    schools.insert(0, "uc_id", range(len(schools)))
    # ATP code is the number at the end of the UC school key.
    schools.insert(1, "atp_code", schools["uc_key"].str.extract(r"(\d+)$", expand=False))
    key_to_id = dict(zip(schools["uc_key"], schools["uc_id"]))

    # One row per year and school for each count we keep.
    def summarize(eth_prefix, measure_code, out_name):
        mask = df["ethnicity"].str.startswith(eth_prefix, na=False) & (df["measure"] == measure_code)
        return df.loc[mask].groupby(["fall_term", "uc_key"])["value"].sum().rename(out_name)

    parts = [
        summarize("All", "App", "applicants"),
        summarize("All", "Adm", "admits"),
        summarize("All", "Enr", "enrollees"),
        summarize("Hispanic", "App", "hispanic_applicants"),
        summarize("African", "App", "black_applicants"),
    ]
    admissions = pd.concat(parts, axis=1).reset_index()
    admissions.insert(1, "uc_id", admissions["uc_key"].map(key_to_id))
    admissions = admissions.drop(columns="uc_key").sort_values(["fall_term", "uc_id"]).reset_index(drop=True)

    count_cols = ["applicants", "admits", "enrollees", "hispanic_applicants", "black_applicants"]
    for col in count_cols:
        admissions[col] = admissions[col].round().astype("Int64")

    return schools.drop(columns="uc_key"), admissions


def main():
    parser = argparse.ArgumentParser(description="Scrape UC admissions by source high school.")
    parser.add_argument("--start", type=int, default=2013, help="First fall term to pull")
    parser.add_argument("--end", type=int, default=2025, help="Last fall term to pull")
    parser.add_argument("--show-browser", action="store_true", help="Run Chrome with a visible window")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = scrape_uc_years(args.start, args.end, headless=not args.show_browser)
    raw_df.to_csv(RAW_DIR / "uc_source_school_raw.csv", index=False)

    schools, admissions = tidy_uc_data(raw_df)
    schools.to_csv(CLEAN_DIR / "uc_schools.csv", index=False)
    admissions.to_csv(CLEAN_DIR / "uc_admissions.csv", index=False)
    print(f"Saved {len(schools):,} schools and {len(admissions):,} school-year rows to {CLEAN_DIR}")


if __name__ == "__main__":
    main()

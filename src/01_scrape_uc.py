"""Scrape UC freshman admissions by California high school from the Tableau dashboard."""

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

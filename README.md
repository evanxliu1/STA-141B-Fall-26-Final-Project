# STA 141B Fall 2026 Final Project: UC Test-Free Admissions

Did the University of California's move to test-free admissions (no SAT/ACT starting with the fall 2021 entering class) change applications, admissions, and enrollment from lower-income California public high schools compared with wealthier schools?

We scrape UC admissions by high school (fall 2013–2025), link each school to its 2019–20 low-income share (students eligible for free or reduced-price meals, FRPM) from the California Department of Education, and compare schools with difference-in-differences, an event study, and a machine-learning counterfactual.

Team: Evan Liu, Samuel Huang, Phuong Thy Nguyen.

## Key Findings

- **No sign that test-free admissions drew more applicants from lower-income schools.** Per +10 points of low-income share, schools had about 0.7% fewer applicants after 2021 (plain DiD). Every method gives a negative estimate (Figure 4).
- **Admission rates rose most at lower-income schools.** The highest low-income quartile went from 58% to 73% admitted, compared with 68% to 70% in the lowest quartile.
- **But those extra admits did not all enroll.** Yield in the highest quartile fell from 47% to 39%, compared with 53% to 49% in the lowest.
- **Lower-income schools were already catching up before 2021.** All pre-trend and placebo checks fail, so the estimates are not clean causal effects. Fall 2021 also overlaps with COVID-19, which this design cannot separate from the policy.

| Applicants, per +10 pp low-income share | 2021–22 | 2023–25 |
|---|---|---|
| Plain DiD | −1.5% | −0.2% (not significant) |
| Trend-adjusted DiD | −2.9% | −2.3% |
| ML counterfactual (ridge regression) | −2.2% | −1.7% |

The ML placebo (2019–20, before the policy) is −0.5%, so part of the ML gap may reflect trends that were already there.

## Figures

**Applicants, admits, and enrollees by low-income quartile** (index, 2017–20 average = 100)

![Applicants, admits, and enrollees by low-income share quartile](output/figures/fig1_index_by_quartile.png)

**Admission rate and yield by quartile, before and after 2021**

![Admission rate and yield by quartile](output/figures/fig6_admit_rate_yield.png)

**Event study** (2020 = reference; bars are 95% confidence intervals)

![Event study by year](output/figures/fig2_event_study.png)

**Applicant event study with the pre-2021 trend extended:** the gap from 0 is what the plain DiD measures, and the gap from the dashed line is what the trend-adjusted DiD measures.

![Applicant event study with linear pre-trend](output/figures/fig5_pretrend_applicants.png)

**School-level change in applicants vs. low-income share**

![Change in applicants vs. low-income share](output/figures/fig3_scatter.png)

**ML counterfactual effects** (actual minus predicted applicant growth) in 10 equal-size groups of schools by low-income share

![Binned ML counterfactual effects](output/figures/fig7_ml_effects_binned.png)

**All estimates side by side**

![Method comparison](output/figures/fig4_method_comparison.png)

**Maps of ML school effects, 2021–22** (red = fewer applicants than predicted, blue = more). **[Open the interactive map](https://raw.githack.com/evanxliu1/STA-141B-Fall-26-Final-Project/main/output/school_effects_map.html)** to switch between 2021–22 and 2023–25, show county averages, and hover over a school for its details (click "Open the page" on the notice screen first). The same file is `output/school_effects_map.html` if you'd rather open it locally.

| California | Los Angeles area |
|---|---|
| [![Statewide map](output/figures/fig8_map_california.png)](https://raw.githack.com/evanxliu1/STA-141B-Fall-26-Final-Project/main/output/school_effects_map.html) | [![Los Angeles map](output/figures/fig9_map_los_angeles.png)](https://raw.githack.com/evanxliu1/STA-141B-Fall-26-Final-Project/main/output/school_effects_map.html) |

## Project Structure

```text
.
├── requirements.txt
├── src/
<<<<<<< Updated upstream
│   ├── 01_scrape_uc.py    # Scrape UC admissions by high school via Selenium + Tableau JS API
│   ├── 02_get_cde.py      # Download and clean 2019-20 CDE school poverty (FRPM) data
│   ├── 03_build_db.py     # Match UC schools to CDE codes (TF-IDF) and build SQLite database
│   └── 04_analyze.py      # Run DiD, event study, placebo, pipeline summaries, and plots
=======
│   ├── 01_scrape_uc.py            # Scrape UC admissions by high school via Selenium + Tableau JS API
│   ├── 02_get_cde.py              # Download and clean CDE FRPM data and the CDE school directory
│   ├── 03_build_db.py             # Match UC schools to CDE codes (TF-IDF) and build the SQLite database
│   ├── 04_analyze.py              # DiD, event study, placebo, trend-adjusted and early/late models, figures 1-3
│   ├── 05_ml_counterfactual.py    # ML counterfactual: predict each school's applicant growth without the policy
│   ├── 06_map.py                  # Interactive folium map of school and county ML effects
│   └── 07_more_analyze.py         # Method comparison table and figures 4-9 (incl. map snapshots)
>>>>>>> Stashed changes
├── data/
│   ├── raw/                       # Raw UC CSV, CDE FRPM Excel, CDE directory, CA county boundaries
│   ├── clean/                     # Cleaned CSV tables used to build the database
│   ├── labels/                    # Hand-labeled UC-CDE name pairs used to check the matcher
│   └── uc_sat.sqlite              # SQLite database: school tables, crosswalk, and panel view
└── output/
    ├── tables/                    # Regression, diagnostic, matching, and ML result CSVs
    ├── figures/                   # PNG figures 1-9
    └── school_effects_map.html    # Interactive map
```

## How to Run

Python 3.11 is recommended. Install dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline in order:

```bash
python src/01_scrape_uc.py --start 2013 --end 2025
python src/02_get_cde.py --years 1920
python src/03_build_db.py
python src/04_analyze.py
python src/05_ml_counterfactual.py
python src/06_map.py
python src/07_more_analyze.py
```

- The scraped and cleaned data are already saved, so you can start from `03_build_db.py` without re-scraping.
- `01_scrape_uc.py` and the map snapshots in `07_more_analyze.py` need Google Chrome. Use `python src/07_more_analyze.py --skip-maps` without it.
- If CDE blocks automated downloads in step 2, place `frpm1920.xlsx` and `pubschls.txt` in `data/raw/` by hand and rerun it.
- `03_build_db.py --matcher fuzzy` reruns with the original fuzzy matcher for comparison.

## Data and Methods

- **UC Information Center:** [Admissions by Source School](https://www.universityofcalifornia.edu/about-us/information-center/admissions-source-school), freshman applicants, admits, and enrollees by California high school, fall 2013–2025.
- **CDE:** [Free or Reduced-Price Meal data](https://www.cde.ca.gov/ds/ad/filessp.asp), 2019–20, used as each school's low-income share.
- **CDE:** [Public school directory](https://www.cde.ca.gov/schooldirectory/report?rid=dl1&tp=txt), for each school's city, coordinates, and magnet/virtual flags.
- **Plotly:** [US county boundaries (GeoJSON)](https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json) for the map.

UC and CDE schools are linked by name: character n-gram TF-IDF similarity, one-to-one matching within each county, and a same-city bonus. This links 1,260 of 1,584 UC schools, covering 94.9% of UC applicants. A labeled sample of 61 pairs found no wrong matches.

The analysis panel keeps 1,087 schools with at least 10 years of data and 5+ applicants per year before 2021. Models are two-way fixed-effects regressions (school and year) with school-clustered standard errors. The ML counterfactual compares ridge regression and gradient boosting with 5-fold cross-validation (ridge wins, R² = 0.22).

## Limitations

- The 2021 class is affected by both the test-free policy and COVID-19, so the gaps can't be attributed to the policy alone.
- Pre-trend and placebo tests fail: lower-income schools were already gaining applicants before 2021.
- The low-income share is measured once (2019–20 FRPM) and applied to all years.
- About 5% of UC applicants come from schools we could not match.

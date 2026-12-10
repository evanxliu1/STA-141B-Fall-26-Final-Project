"""Build an interactive Folium map of school-level and county-level ML effects."""

import copy
import json
import sqlite3
from pathlib import Path

import branca.colormap as cm
import folium
import numpy as np
import pandas as pd
import requests

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_DIR / "data" / "uc_sat.sqlite"
RAW_DIR = PROJECT_DIR / "data" / "raw"
TABLES_DIR = PROJECT_DIR / "output" / "tables"
MAP_PATH = PROJECT_DIR / "output" / "school_effects_map.html"

COUNTIES_URL = "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json"
COUNTIES_PATH = RAW_DIR / "ca_counties.geojson"
CALIFORNIA_FIPS = "06"

# display thresholds for dots, county averages, and color scale (+/- %)
MIN_APPS = 20
MIN_COUNTY_SCHOOLS = 3
COLOR_LIMIT = 40

PERIODS = [
    ("effect_early", "2021-22", True),
    ("effect_late", "2023-25", False),
]


def load_effects():
    """Load ML school effects and attach school info from SQLite."""
    effects = pd.read_csv(TABLES_DIR / "ml_school_effects.csv", dtype={"cds": str})

    con = sqlite3.connect(DB_PATH)
    try:
        info = pd.read_sql(
            "SELECT cds, school, county, city, frpm_pct, latitude, longitude FROM cde_schools",
            con,
        )
    finally:
        con.close()

    # pull metadata from SQLite so schools present in only one period still have full info
    cols = ["cds", "apps", "effect_early", "effect_late"]
    df = effects[cols].merge(info, on="cds", how="left")
    df = df.dropna(subset=["latitude", "longitude"]).copy()

    # convert log-applicant effects to percent changes
    for col, _, _ in PERIODS:
        df[f"{col}_pct"] = 100.0 * (np.exp(df[col]) - 1.0)
    return df


# AI helped me find the county geojson dataset and filter features down to california using the FIPS state code
def load_counties():
    """Load California county geojson shapes, downloading once if needed."""
    if not COUNTIES_PATH.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        resp = requests.get(COUNTIES_URL, timeout=120)
        resp.raise_for_status()

        all_features = resp.json()["features"]
        ca_features = [f for f in all_features if f["properties"]["STATE"] == CALIFORNIA_FIPS]
        geojson = {"type": "FeatureCollection", "features": ca_features}

        with open(COUNTIES_PATH, "w", encoding="utf-8") as f:
            json.dump(geojson, f)
        print(f"Saved {len(ca_features)} county shapes to {COUNTIES_PATH}")
        return geojson

    with open(COUNTIES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def county_summary(effects):
    """Compute applicant-weighted average effect per county for each period."""
    rows = []
    for county, grp in effects.groupby("county"):
        row = {"county": county}
        for col, _, _ in PERIODS:
            valid = grp.dropna(subset=[col, "apps"])
            row[f"{col}_schools"] = len(valid)
            if len(valid) >= MIN_COUNTY_SCHOOLS:
                avg_log = np.average(valid[col], weights=valid["apps"])
                row[f"{col}_pct"] = 100.0 * (np.exp(avg_log) - 1.0)
            else:
                row[f"{col}_pct"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# AI helped me attach county stats to a copied geojson layer and write the Folium style_function and geojson tooltips
def add_county_layer(m, counties, summary, col, period, colormap, show):
    """Add a shaded county polygon layer for one time period."""
    by_county = summary.set_index("county")
    layer_data = copy.deepcopy(counties)

    for feature in layer_data["features"]:
        name = feature["properties"]["NAME"]
        if name in by_county.index:
            pct = by_county.at[name, f"{col}_pct"]
            n = int(by_county.at[name, f"{col}_schools"])
        else:
            pct = np.nan
            n = 0

        if pd.isna(pct):
            feature["properties"]["pct"] = None
            feature["properties"]["label"] = f"too few schools ({n})"
        else:
            feature["properties"]["pct"] = round(float(pct), 1)
            feature["properties"]["label"] = f"{pct:+.1f}% average school effect ({n} schools)"

    def get_fill(feature):
        pct = feature["properties"]["pct"]
        if pct is None:
            return "#cccccc"
        return colormap(np.clip(pct, -COLOR_LIMIT, COLOR_LIMIT))

    def style_county(feature):
        return {
            "fillColor": get_fill(feature),
            "color": "#555555",
            "weight": 0.6,
            "fillOpacity": 0.55,
        }

    def highlight_county(feature):
        return {
            "fillColor": get_fill(feature),
            "color": "#111111",
            "weight": 2.5,
            "fillOpacity": 0.75,
        }

    geo = folium.GeoJson(
        layer_data,
        name=f"Counties: average effect {period}",
        style_function=style_county,
        highlight_function=highlight_county,
        tooltip=folium.GeoJsonTooltip(fields=["NAME", "label"], aliases=["County", period]),
        show=show,
    )
    geo.add_to(m)
    return geo


def add_school_layer(m, effects, col, period, colormap, show):
    """Add circle markers for each school, colored by effect and sized by applicants."""
    group = folium.FeatureGroup(name=f"Schools: effect {period}", show=show)
    shown = effects[(effects["apps"] >= MIN_APPS) & effects[col].notna()]

    for _, row in shown.iterrows():
        pct = row[f"{col}_pct"]
        tooltip = (
            f"<b>{row['school']}</b><br>"
            f"{row['city']}, {row['county']} County<br>"
            f"Low-income share: {row['frpm_pct']:.0%}<br>"
            f"UC applicants per year (2017-20): {row['apps']:.0f}<br>"
            f"Effect {period}: {pct:+.1f}% vs. predicted"
        )
        fill = colormap(np.clip(pct, -COLOR_LIMIT, COLOR_LIMIT))

        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=2 + np.sqrt(row["apps"]) / 2,
            color="#333333",
            weight=0.4,
            fill=True,
            fill_color=fill,
            fill_opacity=0.85,
            tooltip=tooltip,
        ).add_to(group)

    group.add_to(m)
    return group, len(shown)


# AI helped me write the Leaflet event listener so period checkboxes auto-uncheck each other and keep school dots on top
def bind_exclusive_periods(m, county_layers, school_layers):
    """Make 2021-22 and 2023-25 mutually exclusive within counties and within schools."""
    map_var = m.get_name()
    c_early, c_late = county_layers[0].get_name(), county_layers[1].get_name()
    s_early, s_late = school_layers[0].get_name(), school_layers[1].get_name()

    js = f"""
    <script>
    window.addEventListener("load", function() {{
        var mapObj = {map_var};
        var pairs = [
            [{c_early}, {c_late}],
            [{s_early}, {s_late}]
        ];
        var schoolLayers = [{s_early}, {s_late}];

        mapObj.on("overlayadd", function(e) {{
            setTimeout(function() {{
                pairs.forEach(function(pair) {{
                    if (e.layer === pair[0] && mapObj.hasLayer(pair[1])) {{
                        mapObj.removeLayer(pair[1]);
                    }} else if (e.layer === pair[1] && mapObj.hasLayer(pair[0])) {{
                        mapObj.removeLayer(pair[0]);
                    }}
                }});
                schoolLayers.forEach(function(layer) {{
                    if (mapObj.hasLayer(layer)) {{
                        layer.bringToFront();
                    }}
                }});
            }}, 0);
        }});
    }});
    </script>
    """
    m.get_root().html.add_child(folium.Element(js))


def main():
    effects = load_effects()
    counties = load_counties()
    summary = county_summary(effects)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES_DIR / "ml_county_effects.csv", index=False)

    colormap = cm.LinearColormap(
        ["#b2182b", "#f7f7f7", "#2166ac"],
        vmin=-COLOR_LIMIT,
        vmax=COLOR_LIMIT,
        caption="Applicants vs. prediction (%): red = fewer, blue = more",
    )

    m = folium.Map(location=[37.3, -119.5], zoom_start=6, tiles="OpenStreetMap")

    m.get_root().header.add_child(
        folium.Element("<style>path.leaflet-interactive:focus { outline: none; }</style>")
    )

    # add county polygons before school dots so markers stay clickable on top
    county_layers = []
    for col, period, show in PERIODS:
        layer = add_county_layer(m, counties, summary, col, period, colormap, show)
        county_layers.append(layer)

    school_layers = []
    for col, period, show in PERIODS:
        layer, n = add_school_layer(m, effects, col, period, colormap, show)
        school_layers.append(layer)
        print(f"{period}: {n} schools shown")

    colormap.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    bind_exclusive_periods(m, county_layers, school_layers)

    MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    m.save(MAP_PATH)
    print(f"Saved map to {MAP_PATH}")


if __name__ == "__main__":
    main()
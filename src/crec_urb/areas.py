import re
import unicodedata

import geopandas as gpd
import pandas as pd

from .paths import RAW, load_yaml
from .vectors import CRS

BUFFER = 5000  # margin around the cities, in metres
MIN_POP = 100_000


def slug(text):
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", plain).strip("_")


def national_limits():
    path = RAW / "mg_2020_nacional" / "mg_2020_integrado.zip"
    folder = f"/vsizip/{path}/conjunto_de_datos"
    localities, states = (gpd.read_file(f"{folder}/00{k}.shp").to_crs(CRS) for k in ("l", "ent"))
    return localities.rename(columns={"CVEGEO": "cve_loc"})[["cve_loc", "geometry"]], states.set_index("CVE_ENT")


def group_cities(cities):
    """Group number per city. Cities whose margins overlap share one, so no pixel belongs to two areas."""
    margins = cities.set_geometry(cities.buffer(BUFFER))
    pairs = gpd.sjoin(margins[["geometry"]], margins[["geometry"]], predicate="intersects")
    group = pd.Series(range(len(cities)), index=cities.index)
    while True:
        smallest = pairs["index_right"].map(group).groupby(level=0).min()
        if smallest.equals(group):
            return group
        group = smallest


def land_cover_tiles(bounds):
    """GLC_FCS30D tiles are 5 degrees wide, named after their upper left corner, and zipped in pairs."""
    west, south, east, north = bounds
    tiles = {}
    for left in range(-120, -80, 5):
        for top in range(15, 40, 5):
            if left < east and left + 5 > west and top - 5 < north and top > south:
                first = (-left // 10) * 10 - 5 if -left % 10 == 0 else -left
                tiles[f"W{-left}N{top}"] = f"W{first}-W{first + 5}"
    return tiles


def build(localities_2020):
    limits, states = national_limits()
    big = localities_2020[localities_2020["pob"].ge(MIN_POP)]
    cities = limits.merge(big[["cve_loc", "nom_loc", "nom_ent", "pob"]], on="cve_loc")
    if len(cities) != len(big):
        raise ValueError(f"cities without a polygon: {sorted(set(big['cve_loc']) - set(cities['cve_loc']))}")
    cities["grupo"] = group_cities(cities)
    names = {str(k): v for k, v in load_yaml("area_names.yaml").items()}

    areas = {}
    for _, g in sorted(cities.groupby("grupo"), key=lambda t: -t[1]["pob"].sum()):
        g = g.sort_values("pob", ascending=False)
        margin = g.buffer(BUFFER).union_all()
        lead = g.iloc[0]
        name = names.get(lead["cve_loc"], slug(lead["nom_loc"]))
        if name in areas:
            name = f"{name}_{slug(lead['nom_ent'])}"
        study = margin.intersection(states.geometry[states.intersects(margin)].union_all())
        window = gpd.GeoSeries.from_wkt([study.envelope.wkt], crs=CRS).to_crs(4326).total_bounds
        areas[name] = {
            "states": sorted(states.index[states.intersects(margin)]),
            "localities": g["cve_loc"].tolist(),
            "glc_tiles": land_cover_tiles(window),
        }
    return areas, cities

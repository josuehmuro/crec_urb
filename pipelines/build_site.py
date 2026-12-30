"""Data files for the website: one map image and one outline file per area, and an index of cities."""
import argparse
import json
import shutil
from collections import Counter
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

from crec_urb.areas import slug
from crec_urb.features import read_raster
from crec_urb.paths import INTERIM, PROCESSED, ROOT, load_yaml, resolve_areas, run_name
from crec_urb.rasters import CELL
from crec_urb.vectors import CRS

SITE = ROOT / "frontend" / "mapas"
WEB = "EPSG:3857"
# One bit per year in the map image, so any two years can be compared in the browser
OBSERVED = [2000, 2010, 2020, 2025]
PREDICTED = {2030: 2020, 2035: 2025}
INSIDE = 1 << 6


def built_by_year(folder):
    maps = {y: read_raster(folder / f"construido_{y}.tif")[0] == 1 for y in OBSERVED}
    for end, start in PREDICTED.items():
        path = folder / f"crecimiento_{end}.tif"
        if path.exists():
            maps[end] = maps[start] | (read_raster(path)[0] == 1)
    return maps


def write_image(path, code, grid):
    height, width = code.shape
    left, top = grid["transform"].c, grid["transform"].f
    bounds = (left, top - height * CELL, left + width * CELL, top)
    transform, w, h = calculate_default_transform(CRS, WEB, width, height, *bounds)
    out = np.zeros((h, w), "uint8")
    reproject(
        code, out, src_transform=grid["transform"], src_crs=CRS, dst_transform=transform, dst_crs=WEB,
        resampling=Resampling.nearest,
    )
    with rasterio.open(path, "w", driver="PNG", width=w, height=h, count=1, dtype="uint8") as dst:
        dst.write(out, 1)
    path.with_name(path.name + ".aux.xml").unlink(missing_ok=True)
    x0, y1 = transform.c, transform.f
    west, south, east, north = transform_bounds(WEB, 4326, x0, y1 + h * transform.e, x0 + w * transform.a, y1)
    return [[south, west], [north, east]]


def build_area(name, population):
    source, inputs = PROCESSED / name, INTERIM / name
    maps = built_by_year(source)
    owner, grid = read_raster(source / "localidad.tif")
    code = np.where(owner != 255, INSIDE, 0).astype("uint8")
    for bit, year in enumerate([*OBSERVED, *PREDICTED]):
        if year in maps:
            code |= maps[year].astype("uint8") << bit
    bounds = write_image(SITE / f"{name}.png", code, grid)

    cities = gpd.read_parquet(inputs / "localidades.parquet")
    outline = cities.assign(geometry=cities.simplify(25)).to_crs(4326)[["cve_loc", "geometry"]]
    outline.to_file(SITE / f"{name}.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)
    people_2025 = gpd.read_parquet(inputs / "ageb_2025.parquet").groupby("cve_loc")["pob"].sum()

    rows = []
    for i, key in enumerate(cities["cve_loc"]):
        mine, facts = owner == i, population.loc[key]
        people = {y: facts[f"pob_{y}"] for y in (2000, 2010, 2020)} | {2025: people_2025.get(key, np.nan)}
        rows.append(
            {
                "cve": key,
                "nombre": facts["nom_loc"],
                "entidad": facts["nom_ent"],
                "area": name,
                "km2": {y: round(float((m & mine).sum()) * CELL**2 / 1e6, 2) for y, m in maps.items()},
                "pob": {y: int(round(p, 0 if y < 2025 else -2)) for y, p in people.items() if pd.notna(p)},
            }
        )
    return bounds, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("areas", nargs="+")
    p.add_argument("--name", help="folder of the models behind the predictions; default: the area, or nacional")
    args = p.parse_args()
    areas = resolve_areas(args.areas)
    folder = ROOT / "models" / (args.name or run_name(areas))
    shutil.rmtree(SITE, ignore_errors=True)
    SITE.mkdir(parents=True)

    population = pd.read_csv(INTERIM / "localidades_100k.csv", dtype={"cve_loc": str}).set_index("cve_loc")
    quality = pd.read_csv(folder / "por_area.csv", index_col="area")
    run = pd.read_csv(folder / "predicciones.csv")["modelo"].iloc[0]
    index = {"generado": date.today().isoformat(), "modelo": run, "areas_totales": len(load_yaml("areas.yaml"))}
    index |= {"areas": {}, "ciudades": []}
    for name in areas:
        bounds, rows = build_area(name, population)
        index["areas"][name] = {
            "limites": bounds,
            "calidad": {"modelo": round(quality.loc[name, run], 3),
                        "distancia": round(quality.loc[name, "solo_distancia"], 3),
                        "azar": round(quality.loc[name, "tasa_crecimiento"], 3)},
        }
        index["ciudades"] += rows
        print(name, len(rows), flush=True)
    # INEGI gives some cities the same name in two municipalities
    times = Counter((c["entidad"], c["nombre"]) for c in index["ciudades"])
    for c in index["ciudades"]:
        if times[c["entidad"], c["nombre"]] > 1:
            c["nombre"] += f" ({population.loc[c['cve'], 'nom_mun']})"
    index["ciudades"].sort(key=lambda c: (slug(c["entidad"]), slug(c["nombre"])))
    text = json.dumps(index, ensure_ascii=False, separators=(",", ":"))
    (SITE / "indice.json").write_text(text, encoding="utf-8", newline="\n")
    size = sum(f.stat().st_size for f in SITE.iterdir()) / 1e6
    print(f"{len(index['ciudades'])} cities, {size:.1f} MB in {SITE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

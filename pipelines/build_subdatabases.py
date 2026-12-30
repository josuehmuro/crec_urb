"""Raw files -> one clean table or raster per theme and year."""
import argparse
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from crec_urb import census, rasters, vectors
from crec_urb.impute import ageb_2025
from crec_urb.areas import BUFFER, MIN_POP
from crec_urb.paths import INTERIM, load_yaml, resolve_areas

SPAWN = get_context("spawn")  # same behaviour on Windows and Linux; forking after GDAL loads can hang
YEARS = [2000, 2010, 2020, 2025]
COVER_YEARS = [2000, 2010, 2020, 2022]
LARGE = 6_000_000  # cells; above this, fewer years at a time to save memory

AGEB_SOURCES = {
    2000: "mg_2000 + conapo_ageb + iter_2000",
    2010: "scince_2010 + ageb_2010",
    2020: "mg_2020 + ageb_2020",
    2025: "mg_2025 + ageb_2020 + eic_2025",
}
BLOCK_SOURCES = {2000: "ccu_2000", 2010: "scince_2010", 2020: "mg_2020", 2025: "mg_2025"}


def national_tables(rebuild):
    done = INTERIM / "centros_100k.parquet"
    if done.exists() and not rebuild:
        return
    INTERIM.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3, SPAWN) as pool:
        tables = dict(zip((2000, 2010, 2020), pool.map(census.localities, (2000, 2010, 2020))))
    for year, t in tables.items():
        t.to_parquet(INTERIM / f"iter_{year}.parquet")
    big = tables[2020].query("pob >= @MIN_POP")
    out = big[["cve_loc", "nom_loc", "nom_mun", "nom_ent"]].copy()
    for year, t in tables.items():
        out[f"pob_{year}"] = out["cve_loc"].map(t.set_index("cve_loc")["pob"])
    out.to_csv(INTERIM / "localidades_100k.csv", index=False)
    census.centres(out["cve_loc"].tolist()).to_crs(vectors.CRS).to_parquet(done)


def build_ageb(year, states, window):
    parts = []
    for s in states:
        polys = vectors.ageb_polygons(year, s)
        if year == 2025:
            base = vectors.ageb_polygons(2020, s).merge(census.ageb(2020, s), on="cve_ageb")
            ratios = census.eic_ratios(s)
            parts.append(ageb_2025(base, polys, ratios, ratios.loc[f"{s}9979997"]))
            continue
        gdf = polys.merge(census.ageb(year, s).drop(columns="cve_loc"), on="cve_ageb", how="left")
        gdf["cve_loc"] = gdf["cve_ageb"].str[:9]
        source = "conapo_x_iter" if year == 2000 else f"censo_{year}"
        gdf["origen"] = np.where(gdf["pob"].isna(), "sin_dato", source)
        gdf[census.VARS] = gdf[census.VARS].fillna(0)
        parts.append(gdf)
    out = pd.concat(parts, ignore_index=True)
    return out[out.intersects(window)][["cve_ageb", "cve_loc", *census.VARS, "origen", "geometry"]]


def build_year(year, states, window, out):
    ageb = build_ageb(year, states, window)
    ageb.to_parquet(out / f"ageb_{year}.parquet")
    lineage = [(f"ageb_{year}.parquet", AGEB_SOURCES[year], len(ageb))]
    for key, read in {"manzanas": vectors.blocks, "vias_servicios": vectors.features}.items():
        table = pd.concat([read(year, s, window.bounds) for s in states], ignore_index=True)
        table.to_parquet(out / f"{key}_{year}.parquet")
        carried = " + ccu_2000" if key == "vias_servicios" and year > 2000 else ""
        lineage.append((f"{key}_{year}.parquet", BLOCK_SOURCES[year] + carried, len(table)))
    return lineage


def build(name):
    area = load_yaml("areas.yaml")[name]
    states, out = area["states"], INTERIM / name
    out.mkdir(parents=True, exist_ok=True)
    cities = pd.read_csv(INTERIM / "localidades_100k.csv")
    lineage = [("../localidades_100k.csv", "iter_2000 + iter_2010 + iter_2020", len(cities))]

    locs = pd.concat([vectors.locality_polygons(2020, s) for s in states])
    locs = locs[locs["cve_loc"].isin(area["localities"])]
    land = pd.concat([vectors._mg(2020, s, "ent") for s in states]).union_all()
    study = locs.buffer(BUFFER).union_all().intersection(land)
    grid = rasters.make_grid(study)
    window = box(*study.bounds)
    locs.to_parquet(out / "localidades.parquet")
    lineage.append(("localidades.parquet", "mg_2020", len(locs)))
    centres = gpd.read_parquet(INTERIM / "centros_100k.parquet")
    centres = centres[centres["cve_loc"].isin(area["localities"])]
    centres.to_parquet(out / "centros.parquet")
    lineage.append(("centros.parquet", "iter_2020", len(centres)))

    rasters.write(out / "mascara.tif", rasters.burn([study], grid), grid)
    lineage.append(("mascara.tif", "mg_2020", grid["width"] * grid["height"]))
    workers = 2 if grid["width"] * grid["height"] > LARGE else len(YEARS)
    with ProcessPoolExecutor(workers, SPAWN) as pool:
        for rows in pool.map(build_year, YEARS, [states] * 4, [window] * 4, [out] * 4):
            lineage += rows
    report = pd.concat([vectors.projection_report(s, window.bounds) for s in states])
    report.to_csv(out / "proyeccion_2000.csv", index=False)

    dem = rasters.elevation(states, grid)
    slope, aspect = rasters.slope_aspect(dem)
    for key, data in {"elevacion": dem, "pendiente": slope, "orientacion": aspect}.items():
        rasters.write(out / f"{key}.tif", data, grid, np.nan)
        lineage.append((f"{key}.tif", "cem_v4", data.size))
    for year in COVER_YEARS:
        cover = rasters.land_cover(area["glc_tiles"], year, grid)
        rasters.write(out / f"cobertura_{year}.tif", cover, grid, 0)
        lineage.append((f"cobertura_{year}.tif", "glc_fcs30d", cover.size))

    table = pd.DataFrame(lineage, columns=["salida", "fuentes", "registros"])
    table.to_csv(out / "linaje.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("areas", nargs="+")
    p.add_argument("--rebuild", action="store_true", help="repeat finished areas")
    args = p.parse_args()
    national_tables(args.rebuild)
    names, failed = resolve_areas(args.areas), []
    for i, name in enumerate(names, 1):
        if (INTERIM / name / "linaje.csv").exists() and not args.rebuild:
            continue
        start = time.time()
        try:
            build(name)
            print(f"[{i}/{len(names)}] {name}: {time.time() - start:.0f} s", flush=True)
        except Exception:  # one bad area must not stop a national run
            failed.append(name)
            print(f"[{i}/{len(names)}] {name}: FAILED\n{traceback.format_exc()}", flush=True)
    if failed:
        sys.exit(f"failed areas: {', '.join(failed)}")


if __name__ == "__main__":
    main()

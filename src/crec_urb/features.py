import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from scipy import ndimage

from . import rasters
from .paths import CONFIG, load_yaml

_TABLE = pd.read_csv(CONFIG / "training_variables.csv")
VARIABLES = _TABLE["variable"].tolist()
# "articulo" = the paper's variables; "ampliado" adds the densities of the nearest inhabited AGEB
SETS = {"articulo": _TABLE.query("conjunto == 'articulo'")["variable"].tolist(), "ampliado": VARIABLES}
FOLD_BLOCK = 100  # 3 km squares, used to keep neighbouring pixels in the same fold
BUILT_CLASS = 8
# GLC_FCS30D ends in 2022
COVER_YEAR = {2000: 2000, 2010: 2010, 2020: 2020, 2025: 2022}
DISTANCES = {
    "dist_vias": ["calle", "carretera"],
    "dist_ferrocarril": ["ferrocarril"],
    "dist_area_verde": ["area_verde"],
    "dist_templo": ["templo"],
    "dist_cementerio": ["cementerio"],
    "dist_escuela": ["escuela"],
}
DENSITIES = ["pob", "ocupada", "hog_jefa", "hog_jefe", "viviendas", "relig"]
NEIGHBOURS = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])


def read_raster(path):
    with rasterio.open(path) as src:
        grid = {"transform": src.transform, "width": src.width, "height": src.height}
        return src.read(1), grid


def distance_to(present):
    """Metres to the nearest marked cell; the map diagonal when there is none."""
    if not present.any():
        return np.full(present.shape, np.hypot(*present.shape) * rasters.CELL, "float32")
    return (ndimage.distance_transform_edt(~present) * rasters.CELL).astype("float32")


def built_maps(folder, grid):
    """Built = satellite or INEGI block. Cumulative, so a built pixel never reverts.

    Also returns the pixels of unknown date per year: marked only by the blocks of a town that INEGI
    maps for the first time, which may have been there long before.
    """
    built, unknown, previous, mapped = {}, {}, False, None
    for year, cover_year in COVER_YEAR.items():
        satellite = read_raster(folder / f"cobertura_{cover_year}.tif")[0] == rasters.BUILT
        blocks = gpd.read_parquet(folder / f"manzanas_{year}.parquet")
        towns = set(blocks["cve_loc"])
        late = blocks["cve_loc"].isin(towns - mapped if mapped is not None else set())
        known = previous | satellite | rasters.burn(blocks.geometry[~late], grid).astype(bool)
        first_seen = rasters.burn(blocks.geometry[late], grid).astype(bool)
        unknown[year] = first_seen & ~known
        built[year] = previous = known | first_seen
        mapped = towns | (mapped or set())
    return built, unknown


def reclassify(cover, built):
    table = np.zeros(256, "uint8")
    for cls, (_, codes) in load_yaml("land_cover.yaml").items():
        table[codes] = cls
    return np.where(built, BUILT_CLASS, table[cover])


def share_neighbours(built):
    total = ndimage.convolve(built.astype("uint8"), NEIGHBOURS, mode="constant")
    present = ndimage.convolve(np.ones(built.shape, "uint8"), NEIGHBOURS, mode="constant")
    return (total / present).astype("float32")


def _index_raster(geoms, grid):
    """Position of the polygon covering each cell, starting at 1; 0 where there is none."""
    shapes = ((g, i + 1) for i, g in enumerate(geoms))
    shape = (grid["height"], grid["width"])
    return rasterio.features.rasterize(shapes, shape, transform=grid["transform"], dtype="int32")


def _fill_nearest(ids):
    index = ndimage.distance_transform_edt(ids == 0, return_distances=False, return_indices=True)
    return ids[tuple(index)]


def densities(ageb, grid):
    """Share each AGEB total evenly over its cells; "_cerca" extends the nearest inhabited AGEB outwards."""
    own = _index_raster(ageb.geometry, grid)
    lived_in = ageb[ageb["pob"].gt(0)]
    near = _fill_nearest(_index_raster(lived_in.geometry, grid))
    out = {}
    for suffix, table, ids in (("", ageb, own), ("_cerca", lived_in, near)):
        cells = table.geometry.area.to_numpy() / rasters.CELL**2
        for v in DENSITIES:
            values = np.concatenate([[0], table[v].to_numpy("float64") / cells]).astype("float32")
            out[f"dens_{v}{suffix}"] = values[ids]
    return out


def block_id(row, col):
    return (row // FOLD_BLOCK) * 1000 + col // FOLD_BLOCK


def nearest_locality(localities, grid):
    return _fill_nearest(_index_raster(localities.geometry, grid)) - 1


def layers(folder, year, built, grid):
    """All model variables for one year as {name: 2-D array}, in the order of training_variables.csv."""
    out = {k: read_raster(folder / f"{k}.tif")[0] for k in ("elevacion", "pendiente", "orientacion")}
    cover = read_raster(folder / f"cobertura_{COVER_YEAR[year]}.tif")[0]
    out["uso_suelo"] = reclassify(cover, built)
    out["dist_construido"] = distance_to(built)
    out["frac_vecinos"] = share_neighbours(built)

    services = gpd.read_parquet(folder / f"vias_servicios_{year}.parquet")
    for name, kinds in DISTANCES.items():
        geoms = services.loc[services["tipo"].isin(kinds)].geometry
        out[name] = distance_to(rasters.burn(geoms, grid, all_touched=True).astype(bool))
    centres = gpd.read_parquet(folder / "centros.parquet").geometry
    out["dist_centro"] = distance_to(rasters.burn(centres, grid, all_touched=True).astype(bool))
    out |= densities(gpd.read_parquet(folder / f"ageb_{year}.parquet"), grid)
    return {v: out[v] for v in VARIABLES}

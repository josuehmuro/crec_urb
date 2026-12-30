import zipfile

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy import ndimage

from .paths import RAW
from .vectors import CRS

CELL = 30
BUILT = 190  # impervious surface class in GLC_FCS30D
GLC_FIRST_YEAR = 2000


def make_grid(geom):
    x0, y0, x1, y1 = geom.bounds
    left, top = np.floor(x0 / CELL) * CELL, np.ceil(y1 / CELL) * CELL
    width, height = int(np.ceil((x1 - left) / CELL)), int(np.ceil((top - y0) / CELL))
    return {"transform": from_origin(left, top, CELL, CELL), "width": width, "height": height}


def write(path, data, grid, nodata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "crs": CRS, "count": 1, "dtype": data.dtype, "nodata": nodata, "compress": "deflate"}
    with rasterio.open(path, "w", **profile, **grid) as dst:
        dst.write(data, 1)


def burn(geoms, grid, all_touched=False):
    shape = (grid["height"], grid["width"])
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, "uint8")
    return rasterize(geoms, shape, transform=grid["transform"], all_touched=all_touched, dtype="uint8")


def warp(path, grid, band, resampling, dtype, fill):
    out = np.full((grid["height"], grid["width"]), fill, dtype)
    with rasterio.open(path) as src:
        reproject(
            rasterio.band(src, band), out, dst_transform=grid["transform"], dst_crs=CRS,
            resampling=resampling, dst_nodata=fill, init_dest_nodata=False,
        )
    return out


def elevation(states, grid):
    out = np.full((grid["height"], grid["width"]), np.nan, "float32")
    for s in states:
        path = RAW / "cem_v4" / f"e{s}_cem_r15_v4_tif.zip"
        tif = next(n for n in zipfile.ZipFile(path).namelist() if n.lower().endswith((".tif", ".tiff")))
        dem = warp(f"/vsizip/{path}/{tif}", grid, 1, Resampling.average, "float32", np.nan)
        out = np.where(np.isnan(out), dem, out)
    if np.isnan(out).all():
        raise ValueError("no elevation data in this window")
    # Beyond the coast or the border there is no data; the nearest value avoids false slopes at the edge
    index = ndimage.distance_transform_edt(np.isnan(out), return_distances=False, return_indices=True)
    return out[tuple(index)]


def slope_aspect(dem):
    """Slope in degrees; aspect in degrees clockwise from north, -1 where flat."""
    south, east = np.gradient(dem, CELL)
    slope = np.degrees(np.arctan(np.hypot(south, east)))
    aspect = np.degrees(np.arctan2(-east, south)) % 360
    aspect[slope < 1e-3] = -1
    return slope.astype("float32"), aspect.astype("float32")


def land_cover(tiles, year, grid):
    out = np.zeros((grid["height"], grid["width"]), "uint8")
    for t in tiles:
        path = RAW / "glc_fcs30d" / f"glc_fcs30d_20002022_{t.lower()}_annual.tif"
        data = warp(path, grid, year - GLC_FIRST_YEAR + 1, Resampling.nearest, "uint8", 0)
        out = np.where(out == 0, data, out)
    return out

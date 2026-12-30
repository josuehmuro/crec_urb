"""Sub-databases -> model layers and one training table per area."""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from crec_urb import features, rasters
from crec_urb.paths import INTERIM, PROCESSED, resolve_areas
from crec_urb.vectors import CRS

# start year -> (end year, role). The last two have no outcome yet.
PERIODS = {
    2000: (2010, "entrenamiento"),
    2010: (2020, "validacion"),
    2020: (2030, "prediccion"),
    2025: (2035, "prediccion"),
}


def save_layers(path, stack, grid):
    profile = {"driver": "GTiff", "crs": CRS, "dtype": "float32", "count": len(stack), "compress": "deflate"}
    with rasterio.open(path, "w", **profile, **grid) as dst:
        for i, (name, data) in enumerate(stack.items(), 1):
            dst.write(data.astype("float32"), i)
            dst.set_band_description(i, name)


def build(name):
    source, target = INTERIM / name, PROCESSED / name
    target.mkdir(parents=True, exist_ok=True)
    mask, grid = features.read_raster(source / "mascara.tif")
    mask = mask == 1
    built, unknown = features.built_maps(source, grid)
    localities = gpd.read_parquet(source / "localidades.parquet").reset_index(drop=True)
    owner = features.nearest_locality(localities, grid)

    tables, summary = [], []
    for start, (end, role) in PERIODS.items():
        stack = features.layers(source, start, built[start], grid)
        save_layers(target / f"capas_{start}.tif", {**stack, "construido": built[start], "mascara": mask}, grid)

        dated = ~unknown[end] if end in unknown else True
        row, col = np.nonzero(mask & ~built[start] & dated)
        table = pd.DataFrame({k: v[row, col] for k, v in stack.items()})
        table.insert(0, "area", name)
        table.insert(1, "periodo", f"{start}-{end}")
        table.insert(2, "conjunto", role)
        table.insert(3, "cve_loc", localities["cve_loc"].to_numpy()[owner[row, col]])
        table.insert(4, "bloque", features.block_id(row, col))
        table.insert(5, "fila", row.astype("int32"))
        table.insert(6, "columna", col.astype("int32"))
        outcome = built[end][row, col] if end in built else np.full(len(row), pd.NA)
        table["crece"] = pd.array(outcome, dtype="Int8")
        tables.append(table)
        grown = int(table["crece"].sum()) if end in built else None
        summary.append(
            {
                "periodo": f"{start}-{end}",
                "conjunto": role,
                "pixeles_estudio": int(mask.sum()),
                "construidos_inicio": int((built[start] & mask).sum()),
                "sin_fecha": int((unknown[end] & mask).sum()) if end in unknown else 0,
                "candidatos": len(table),
                "crecen": grown,
                "tasa_crecimiento": grown / len(table) if grown else None,
            }
        )

    data = pd.concat(tables, ignore_index=True)
    text = ["area", "periodo", "conjunto", "cve_loc"]
    data[text] = data[text].astype("category")
    data.to_parquet(target / "base_entrenamiento.parquet", index=False)
    # Position in localidades.parquet of the city each pixel is assigned to
    rasters.write(target / "localidad.tif", np.where(mask, owner, 255).astype("uint8"), grid, 255)
    for year, b in built.items():
        rasters.write(target / f"construido_{year}.tif", (b & mask).astype("uint8"), grid)
    pd.DataFrame(summary).assign(area=name).to_csv(target / "resumen.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("areas", nargs="+")
    p.add_argument("--rebuild", action="store_true", help="repeat finished areas")
    args = p.parse_args()
    names = resolve_areas(args.areas)
    for i, name in enumerate(names, 1):
        if args.rebuild or not (PROCESSED / name / "resumen.csv").exists():
            build(name)
            print(f"[{i}/{len(names)}] {name}", flush=True)
    table = pd.concat([pd.read_csv(PROCESSED / n / "resumen.csv") for n in names])
    counts = ["pixeles_estudio", "candidatos", "crecen"]
    total = table.groupby(["periodo", "conjunto"], as_index=False)[counts].sum(min_count=1)
    print(total.to_string(index=False))


if __name__ == "__main__":
    main()

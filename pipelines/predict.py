"""Growth maps to 2030 (from 2020 data only) and 2035 (from imputed 2025 data) with the best model.

The model is trained again on both observed decades with the parameters already chosen. It ranks
pixels; how many grow comes from a scenario: each area repeats its growth of 2010-2020.
"""
import argparse
import json

import geopandas as gpd
import numpy as np
import pandas as pd

from crec_urb import features, rasters
from crec_urb.models import data
from crec_urb.models.device import pick_device
from crec_urb.models.tabular import SVM, Boosting, Network
from crec_urb.models.tasks import MAX_ROWS, clear_cache, on_disk
from crec_urb.models.unet import UNet, load_maps
from crec_urb.paths import INTERIM, PROCESSED, ROOT, resolve_areas, run_name

HORIZONS = {2020: 2030, 2025: 2035}
CELL_KM2 = rasters.CELL**2 / 1e6


def train(cls, params, variable_set, areas, options):
    """Model and encoder fitted on 2000-2010 and 2010-2020 together."""
    periods = [data.load_period(areas, p, limit=MAX_ROWS // 2) for p in (data.TRAIN, data.TEST)]
    rows = pd.concat(periods, ignore_index=True)
    encoder = data.Encoder(variable_set).fit(rows)
    if cls is not UNet:
        return cls(params, **options).fit(encoder.transform(rows), data.outcome(rows)), encoder
    images = []
    clear_cache()
    for period in (data.TRAIN, data.TEST):
        table = data.load_period(areas, period, columns=[])
        for area, idx in table.groupby("area", observed=True).indices.items():
            inputs = on_disk(encoder, area, period[:4])
            place = table[["fila", "columna"]].to_numpy()[idx]
            grown, used = (np.zeros(inputs.shape[1:], bool) for _ in range(2))
            grown[tuple(place.T)], used[tuple(place.T)] = data.outcome(table)[idx], True
            images.append((inputs, grown, used, place))
    return UNet(params, **options).fit(images, encoder.names), encoder


def score_map(model, encoder, maps, candidates):
    out = np.full(candidates.shape, np.nan, "float32")
    if isinstance(model, UNet):
        out[candidates] = model.predict(np.moveaxis(encoder.transform(maps), -1, 0))[candidates]
    else:
        out[candidates] = model.predict(encoder.transform({k: v[candidates] for k, v in maps.items()}))
    return out


def grow(score, amount):
    """The pixels with the highest scores, as many as the scenario asks for."""
    out = np.zeros(score.shape, "uint8")
    order = np.argsort(np.where(np.isnan(score), -np.inf, score), axis=None)[::-1]
    out.flat[order[: min(amount, np.isfinite(score).sum())]] = 1
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("areas", nargs="+")
    p.add_argument("--name", help="folder for the results; default: the area, or nacional")
    p.add_argument("--run", help="for example xgboost_ampliado; default: the best in comparacion.csv")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    areas = resolve_areas(args.areas)
    folder = ROOT / "models" / (args.name or run_name(areas))
    ranking = pd.read_csv(folder / "comparacion.csv", index_col="modelo")
    run = args.run or ranking.drop(index=["sin_cambio", "solo_distancia"])["pr_auc"].idxmax()
    kind, variable_set = run.rsplit("_", 1)
    cls = {m.name: m for m in (SVM, Boosting, Network, UNet)}[kind]
    params = json.loads((folder / run / "parametros.json").read_text(encoding="utf-8"))
    print(f"model: {run} (PR-AUC {ranking.loc[run, 'pr_auc']:.3f} in 2010-2020)", flush=True)
    options = {"threads": args.threads, "device": pick_device()[0]}
    model, encoder = train(cls, params, variable_set, areas, options)

    rows = []
    for area in areas:
        source = PROCESSED / area
        owner, grid = features.read_raster(source / "localidad.tif")
        cities = gpd.read_parquet(INTERIM / area / "localidades.parquet")["cve_loc"].tolist()
        observed = data.summary([area], data.TEST).loc[area]
        for start, end in HORIZONS.items():
            maps = load_maps(area, start)
            built = maps["construido"] == 1
            candidates = (maps["mascara"] == 1) & ~built
            score = score_map(model, encoder, maps, candidates)
            grown = grow(score, int(observed["crecen"]))
            rasters.write(source / f"puntaje_{end}.tif", score, grid, np.nan)
            rasters.write(source / f"crecimiento_{end}.tif", grown, grid)
            for i, key in enumerate(cities):
                mine = owner == i
                now, new = (float((m & mine).sum()) * CELL_KM2 for m in (built, grown == 1))
                row = {"area": area, "cve_loc": key, "desde": start, "hasta": end}
                rows.append(row | {"km2_inicio": now, "km2_nuevos": new})
    out = pd.DataFrame(rows).assign(modelo=run)
    names = pd.read_csv(INTERIM / "localidades_100k.csv", dtype={"cve_loc": str})[["cve_loc", "nom_loc", "nom_ent"]]
    out = out.merge(names, on="cve_loc")
    out["crecimiento_pct"] = 100 * out["km2_nuevos"] / out["km2_inicio"]
    out.round(3).to_csv(folder / "predicciones.csv", index=False)
    print(out.groupby("hasta")[["km2_inicio", "km2_nuevos"]].sum().round(1).to_string())


if __name__ == "__main__":
    main()

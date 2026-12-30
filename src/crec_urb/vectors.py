import io
import re
import zipfile

import ezdxf
import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point, box

from .paths import RAW, load_states, load_yaml

CRS = "EPSG:6372"
MIN_FIT = 0.5  # a few small towns have files with unusable coordinates
PERSISTENT = ["carretera", "ferrocarril"]
# The 2000 cartography does not declare its projection: ITRF92 LCC or ITRF92 UTM 11-16N
CANDIDATES = [6362, *range(4484, 4490)]


def _framework(year, state):
    return RAW / f"mg_{year}" / f"{state}_{load_states().mg_slug[state]}.zip"


def _read(path, bbox=None):
    window = None if bbox is None else gpd.GeoSeries([box(*bbox).buffer(100)], crs=CRS)
    gdf = gpd.read_file(path, bbox=window)
    # SCINCE declares ITRF92 LCC without an EPSG code
    if gdf.crs is None or gdf.crs.to_epsg() is None:
        gdf = gdf.set_crs(6362, allow_override=True)
    gdf = gdf.to_crs(CRS)
    return gdf.cx[bbox[0] : bbox[2], bbox[1] : bbox[3]] if bbox is not None else gdf


def _scince(state, layer, bbox=None):
    return _read(f"/vsizip/{RAW / 'scince_2010' / f'{state}_scince_zip.zip'}/{state}/{layer}.shp", bbox)


def _mg(year, state, layer, bbox=None):
    gdf = _read(f"/vsizip/{_framework(year, state)}/conjunto_de_datos/{state}{layer}.shp", bbox)
    if layer in ("m", "e", "sia", "sip", "sil"):
        # Since 2020 rural towns are mapped too; 2000 and 2010 only have urban ones
        gdf = gdf[gdf["AMBITO"].str.strip().str.upper().eq("URBANA")]
    return gdf


def ageb_polygons(year, state):
    if year == 2000:
        outer = RAW / "mg_2000" / "702825292843_s.zip"
        inner = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(outer).read("mgau2000.zip")))
        shp = next(n for n in inner.namelist() if n.lower().endswith(".shp"))
        gdf = gpd.read_file(f"/vsizip//vsizip/{outer}/mgau2000.zip/{shp}", where=f"CLVAGB LIKE '{state}%'")
        gdf = gdf.to_crs(CRS)
        gdf["cve_ageb"] = gdf["CLVAGB"].str.replace("-", "")
    else:
        gdf = _scince(state, "ageb_urb") if year == 2010 else _mg(year, state, "a")
        gdf["cve_ageb"] = gdf["CVEGEO"].str.strip()
    gdf = gdf.loc[gdf["cve_ageb"].str.len().eq(13), ["cve_ageb", "geometry"]]
    return gdf.assign(geometry=gdf.geometry.make_valid()).dissolve("cve_ageb", as_index=False)


def locality_polygons(year, state):
    gdf = _mg(year, state, "l")
    return gdf.rename(columns={"CVEGEO": "cve_loc", "NOMGEO": "nom_loc"})[["cve_loc", "nom_loc", "geometry"]]


def _match_crs(geoms, reference, prefer=None):
    """Return the candidate projection that best overlaps the georeferenced AGEB polygons, and its fit (0-1)."""
    target = reference.union_all()
    zone = target.buffer(200)
    scores = {}
    for epsg in CANDIDATES:
        try:
            g = gpd.GeoSeries(geoms.values, crs=epsg).to_crs(CRS)
        except Exception:
            continue
        if g.geom_type.isin(["Polygon", "MultiPolygon"]).all():
            u = g.make_valid().union_all()
            scores[epsg] = u.intersection(target).area / u.union(target).area
        else:
            scores[epsg] = g.within(zone).mean()
    best = max(scores, key=scores.get)
    if prefer in scores and scores[prefer] >= scores[best] - 0.15:
        best = prefer
    return best, scores[best]


def _dxf_entities(raw):
    # Encodings vary by state; latin-1 reads any byte, and only layer names and coordinates are used
    doc = ezdxf.read(io.StringIO(raw.decode("latin-1").replace("\r\n", "\n")))
    labels = {lab: kind for kind, labs in load_yaml("layer_types.yaml")["dxf_2000"].items() for lab in labs}
    rows = []
    for e in doc.modelspace():
        kind = labels.get(e.dxf.layer)
        if kind is None:
            continue
        if e.dxftype() == "INSERT":
            rows.append((kind, Point(e.dxf.insert.x, e.dxf.insert.y)))
        elif e.dxftype() == "POLYLINE" and len(e) > 1:
            rows.append((kind, LineString([p.dxf.location.vec2 for p in e.vertices])))
    return pd.DataFrame(rows, columns=["tipo", "geometry"])


def _cartography_2000(state, bbox):
    """Blocks and labelled entities of the 2000 urban cartography, with the projection found for each file."""
    outer = RAW / "ccu_2000" / f"{load_states().ccu_path[state].split('/')[-1]}_s.zip"
    archive = zipfile.ZipFile(outer)
    inner_name = next(n for n in archive.namelist() if n.lower().endswith(".zip"))
    inner = zipfile.ZipFile(io.BytesIO(archive.read(inner_name)))
    ref = ageb_polygons(2000, state)
    ref["cve_loc"] = ref["cve_ageb"].str[:9]
    near = ref[ref.intersects(box(*bbox))]["cve_loc"].unique()

    blocks, entities, report = [], [], []
    for loc in near:
        polys = ref[ref["cve_loc"].eq(loc)].geometry
        key = loc[2:]
        shp = next((n for n in inner.namelist() if re.search(rf"/.?{key}m[^/]*\.shp$", n, re.I)), None)
        dxf = next((n for n in archive.namelist() if re.search(rf"/.?{key}\.dxf$", n, re.I)), None)
        found = None
        if shp:
            gdf = gpd.read_file(f"/vsizip//vsizip/{outer}/{inner_name}/{shp}")
            epsg, score = _match_crs(gdf.geometry.make_valid().representative_point(), polys)
            if score >= MIN_FIT:
                found = epsg
                geoms = gdf.set_crs(epsg, allow_override=True).to_crs(CRS).geometry
                blocks.append(gpd.GeoDataFrame({"cve_loc": loc, "geometry": geoms}, crs=CRS))
            report.append((loc, "manzanas", epsg, round(score, 3), len(gdf)))
        if dxf:
            ents = _dxf_entities(archive.read(dxf))
            # Rail and road lines leave the city, so only point services are used to find the projection
            points = gpd.GeoSeries([g for g in ents["geometry"] if g.geom_type == "Point"])
            if len(points):
                epsg, score = _match_crs(points, polys, prefer=found)
                if score >= MIN_FIT:
                    entities.append(gpd.GeoDataFrame(ents, crs=epsg).to_crs(CRS))
                report.append((loc, "dxf", epsg, round(score, 3), len(ents)))
    report = pd.DataFrame(report, columns=["cve_loc", "archivo", "epsg", "ajuste", "n"])
    return _stack(blocks, "cve_loc"), _stack(entities, "tipo"), report


def _stack(parts, column):
    if not parts:  # a state can touch an area without having cities in it
        return gpd.GeoDataFrame({column: []}, geometry=gpd.GeoSeries([], crs=CRS))
    return pd.concat(parts, ignore_index=True)


def _clip(gdf, bbox):
    return gdf.cx[bbox[0] : bbox[2], bbox[1] : bbox[3]].reset_index(drop=True)


def blocks(year, state, bbox):
    if year == 2000:
        gdf = _clip(_cartography_2000(state, bbox)[0], bbox)
    else:
        gdf = _scince(state, "manzanas", bbox) if year == 2010 else _mg(year, state, "m", bbox)
        gdf = gdf.assign(cve_loc=gdf["CVEGEO"].str[:9]).reset_index(drop=True)
    gdf["geometry"] = gdf.geometry.make_valid()
    return gdf[["cve_loc", "geometry"]]


def projection_report(state, bbox):
    return _cartography_2000(state, bbox)[2]


def features(year, state, bbox):
    """Streets, rail and services with one unified type per row."""
    if year == 2000:
        manzanas, entities, _ = _cartography_2000(state, bbox)
        # 2000 has no street centrelines; streets are the gaps between blocks
        streets = gpd.GeoDataFrame({"tipo": "calle", "geometry": manzanas.boundary}, crs=CRS)
        return _clip(pd.concat([streets, entities], ignore_index=True), bbox)
    if year == 2010:
        streets = _scince(state, "eje_vial", bbox)
        services = [_scince(state, f"servicios_{k}", bbox) for k in "apl"]
    else:
        streets = _mg(year, state, "e", bbox)
        services = [_mg(year, state, k, bbox) for k in ("sia", "sip", "sil")]
    highway = streets["TIPOVIAL"].str.upper().isin(["CARRETERA", "AUTOPISTA"])
    parts = [gpd.GeoDataFrame({"tipo": highway.map({True: "carretera", False: "calle"}), "geometry": streets.geometry})]
    kinds = {lab: k for k, labs in load_yaml("layer_types.yaml")["geografico"].items() for lab in labs}
    for s in services:
        label = s["GEOGRAFICO"].str.strip().str.upper()
        kind = label.map(kinds).fillna((label + "|" + s["TIPO"].str.strip().str.upper()).map(kinds))
        parts.append(gpd.GeoDataFrame({"tipo": kind, "geometry": s.geometry})[kind.notna()])
    # Later editions map few highways and rail lines outside the city, so those of 2000 are carried forward
    old = features(2000, state, bbox)
    parts.append(old[old["tipo"].isin(PERSISTENT)])
    return pd.concat(parts, ignore_index=True)

import io
import re
import zipfile

import geopandas as gpd
import pandas as pd

from .paths import INTERIM, RAW, load_yaml

VARS = ["pob", "ocupada", "hog_jefa", "hog_jefe", "viviendas", "relig"]
KEYS = {
    *("entidad", "nom_ent", "mun", "nom_mun", "loc", "nom_loc", "ageb", "mza"),
    *("cvegeo", "estimador", "longitud", "latitud"),
}
SUPPRESSED = 1.5
# EIC 2025 only covers private dwellings, so 2025/2020 ratios use that base in both years
EIC_BASE = {
    "pob": "pob_vivpar",
    "ocupada": "ocupada",
    "hog_jefa": "hog_jefa",
    "hog_jefe": "hog_jefe",
    "viviendas": "viviendas_vivpar",
}


def raw_zip(source, state=None):
    # "_10_" and not "10", which would also match 2010
    return next((RAW / source).glob(f"*_{state}[_.]*zip" if state else "*.zip"))


def read_table(source, state=None):
    path = raw_zip(source, state)
    with zipfile.ZipFile(path) as z:
        # Skip the data dictionaries; in small states they are larger than the data
        names = [n for n in z.namelist() if re.search(r"\.(csv|txt)$", n, re.I)]
        names = [n for n in names if not re.search(r"(^|/)(fd_|diccionario)", n, re.I)]
        raw = z.read(max(names, key=lambda n: z.getinfo(n).file_size))
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    keep = KEYS | {c for cols in load_yaml("census_variables.yaml").get(source, {}).values() for c in cols}
    df = pd.read_csv(io.StringIO(text), dtype=str, usecols=lambda c: c.lower() in keep)
    return df.rename(columns=str.lower)


def to_number(s):
    s = s.str.strip().replace("*", str(SUPPRESSED))
    return pd.to_numeric(s, errors="coerce")


def standardize(df, source):
    spec = load_yaml("census_variables.yaml")[source]
    return pd.DataFrame({v: sum(to_number(df[c]) for c in cols) for v, cols in spec.items()}, index=df.index)


def _geo_key(df):
    return df["entidad"].str.zfill(2) + df["mun"].str.zfill(3) + df["loc"].str.zfill(4)


def localities(year):
    source = f"iter_{year}"
    df = read_table(source)
    out = standardize(df, source)
    out.insert(0, "cve_loc", _geo_key(df))
    out.insert(1, "nom_loc", df["nom_loc"].str.strip())
    out.insert(2, "nom_mun", df["nom_mun"].str.strip())
    out.insert(3, "nom_ent", df["nom_ent"].str.strip())
    if "relig_5ymas" in out:
        out["relig"] = out["pob"] * out.pop("relig_5ymas") / out.pop("pob_5ymas")
    real = df["loc"].str.zfill(4).lt("9998") & df["loc"].str.zfill(4).ne("0000") & df["mun"].str.zfill(3).ne("000")
    return out[real].reset_index(drop=True)


def locality_totals(year):
    """Same as localities(), from the copy saved by the pipeline when there is one."""
    saved = INTERIM / f"iter_{year}.parquet"
    return pd.read_parquet(saved) if saved.exists() else localities(year)


def centres(keys):
    """City centres: INEGI's reference point for each locality in the 2020 census."""
    df = read_table("iter_2020")
    df = df.set_index(_geo_key(df)).loc[keys]
    dms = {c: df[c].str.extract(r"(\d+)\D+(\d+)\D+([\d.]+)").astype(float) for c in ("longitud", "latitud")}
    lon, lat = (d[0] + d[1] / 60 + d[2] / 3600 for d in dms.values())
    points = gpd.points_from_xy(-lon, lat)
    return gpd.GeoDataFrame({"cve_loc": list(keys)}, geometry=points, crs=6365)


def _ageb_census(year, state):
    source = f"ageb_{year}"
    df = read_table(source, state)
    out = standardize(df, source)
    out.insert(0, "cve_ageb", _geo_key(df) + df["ageb"].str.zfill(4))
    out.insert(1, "cve_loc", _geo_key(df))
    blocks = df["mza"].str.zfill(3)
    is_ageb = blocks.eq("000") & df["ageb"].str.zfill(4).ne("0000")
    is_loc = blocks.eq("000") & df["ageb"].str.zfill(4).eq("0000") & df["loc"].str.zfill(4).ne("0000")
    return out[is_ageb].reset_index(drop=True), out[is_loc].drop(columns="cve_ageb").set_index("cve_loc")


def ageb_2000(state):
    """Population by AGEB from CONAPO; the other variables are locality totals shared out by population."""
    raw = (RAW / "conapo_ageb" / "base_marginacion_ageb_00-10.csv").read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    df = pd.read_csv(io.StringIO(text), dtype=str)
    df = df[df.iloc[:, -1].str.strip().eq("2000") & df["CVE_ENT"].str.zfill(2).eq(state)]
    # The file drops the leading zero of states 01 to 09
    out = pd.DataFrame({"cve_ageb": df["CVE_AGEB"].str.strip().str.zfill(13), "pob": pd.to_numeric(df["POB_TOT"])})
    out.insert(1, "cve_loc", out["cve_ageb"].str[:9])
    totals = locality_totals(2000).set_index("cve_loc")
    for v in VARS[1:]:
        out[v] = out["pob"] * out["cve_loc"].map(totals[v] / totals["pob"])
    return out.reset_index(drop=True)


def ageb(year, state):
    if year == 2000:
        return ageb_2000(state)
    return _ageb_census(year, state)[0][["cve_ageb", "cve_loc", *VARS]]


def eic_ratios(state):
    """2025/2020 change per locality of 50k+ and for the rest of the state, with the 2025 CV in percent."""
    df = read_table("eic_2025", state)
    out = standardize(df, "eic_2025")
    out["cve_loc"], out["kind"] = df["cvegeo"].str.zfill(9), df["estimador"].str.strip().str.lower()
    value = out[out["kind"].eq("valor")].set_index("cve_loc")
    cv = out[out["kind"].str.startswith("coeficiente")].set_index("cve_loc")
    base = _ageb_census(2020, state)[1]
    large = value.index.intersection(base.index)
    raw = read_table("ageb_2020", state)
    whole = standardize(raw, "ageb_2020")[raw["mun"].str.zfill(3).eq("000")].iloc[0]
    rest = f"{state}9979997"
    base.loc[rest] = whole - base.loc[large].sum()
    keys = [*large, rest]
    ratios = pd.DataFrame({v: value.loc[keys, c] / base.loc[keys, c] for v, c in EIC_BASE.items()})
    return ratios.join(cv.loc[keys, list(EIC_BASE.values())].set_axis([f"cv_{v}" for v in EIC_BASE], axis=1))

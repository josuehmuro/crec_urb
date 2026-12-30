import geopandas as gpd
import pandas as pd

from .census import EIC_BASE, VARS


def ageb_2025(ageb_2020, polygons_2025, ratios, small_ratio):
    """Scale 2020 AGEB values by each locality's 2025/2020 change.

    AGEBs created after 2020 take the density of the nearest 2020 AGEB. Locality totals are then
    rescaled so they equal the 2020 total times the EIC ratio. Religion is not in the EIC and keeps
    its 2020 total.
    """
    base = ageb_2020.set_index("cve_ageb")
    out = polygons_2025.copy()
    out["cve_loc"] = out["cve_ageb"].str[:9]
    known = out["cve_ageb"].isin(base.index)
    out["origen"] = known.map({True: "censo_2020_x_eic", False: "ageb_vecina_x_eic"})

    donor = out["cve_ageb"].where(known)
    if (~known).any():
        points = gpd.GeoDataFrame(geometry=out.loc[~known].representative_point())
        near = gpd.sjoin_nearest(points, base[["geometry"]], how="left")
        donor[~known] = near[~near.index.duplicated()].iloc[:, -1]
    area_ratio = out.geometry.area.to_numpy() / base.geometry.area.loc[donor].to_numpy()
    totals = ageb_2020.groupby("cve_loc")[VARS].sum()
    for v in VARS:
        x = pd.Series(base[v].loc[donor].to_numpy("float64"), index=out.index)
        x[~known] *= area_ratio[~known.to_numpy()]
        change = out["cve_loc"].map(ratios[v]).fillna(small_ratio[v]) if v in EIC_BASE else 1.0
        target = out["cve_loc"].map(totals[v]) * change
        current = x.groupby(out["cve_loc"]).transform("sum")
        factor = (target / current).where(target.notna() & current.gt(0), change)
        out[v] = x * factor
    return out

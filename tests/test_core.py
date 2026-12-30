import io
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box

from crec_urb import census, download, features, rasters
from crec_urb.census import VARS, to_number
from crec_urb.impute import ageb_2025
from crec_urb.paths import load_yaml
from crec_urb.vectors import CRS, _match_crs


def test_suppressed_cells_are_not_lost():
    assert to_number(pd.Series(["*", "7", "N/D"])).tolist()[:2] == [1.5, 7]


def _agebs(keys, boxes, **values):
    gdf = gpd.GeoDataFrame({"cve_ageb": keys}, geometry=[box(*b) for b in boxes], crs=CRS)
    return gdf.assign(cve_loc=gdf["cve_ageb"].str[:9], **values)


def test_imputation_keeps_locality_totals():
    squares = [(0, 0, 100, 100), (100, 0, 200, 100), (200, 0, 250, 100)]
    keys = ["3205600010001", "3205600010002", "3205600010003"]
    old = _agebs(keys[:2], squares[:2], **{v: [100, 300] for v in VARS})
    new = _agebs(keys, squares)
    ratios = pd.DataFrame({v: [1.1] for v in VARS}, index=["320560001"])
    out = ageb_2025(old, new[["cve_ageb", "geometry"]], ratios, ratios.iloc[0])
    assert out["pob"].sum() == pytest.approx(440)
    assert out["relig"].sum() == pytest.approx(400)
    assert out["origen"].tolist() == ["censo_2020_x_eic"] * 2 + ["ageb_vecina_x_eic"]
    # the new AGEB is half the size of its neighbour, so it gets half its people
    assert out["pob"][2] / out["pob"][1] == pytest.approx(0.5)


def test_projection_is_recovered():
    ref = gpd.GeoSeries([box(2436000, 1190000, 2442000, 1196000)], crs=CRS)
    points = ref.sample_points(50, rng=0).explode().to_crs(4486)
    epsg, score = _match_crs(gpd.GeoSeries(points.values), ref)
    assert (epsg, score) == (4486, 1.0)


@pytest.mark.parametrize("dz_east, dz_north, aspect", [(-1, 0, 90), (0, 1, 180), (1, 0, 270), (0, -1, 0)])
def test_aspect_points_downhill(dz_east, dz_north, aspect):
    rows, cols = np.mgrid[0:5, 0:5].astype(float)
    dem = rasters.CELL * (dz_east * cols - dz_north * rows)
    slope, got = rasters.slope_aspect(dem)
    assert slope[2, 2] == pytest.approx(45)
    assert got[2, 2] == pytest.approx(aspect)


def test_html_error_page_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "RAW", tmp_path)
    monkeypatch.setattr(download, "MANIFEST", tmp_path / "manifest.csv")
    monkeypatch.setattr(download, "_stream", lambda url: iter([b"<!DOCTYPE html>"]))
    with pytest.raises(OSError):
        download.fetch({"path": "x/a.zip", "url": "u", "member": ""})
    assert not list(tmp_path.rglob("*.zip*"))


def test_distance_and_neighbours():
    built = np.zeros((5, 5), bool)
    built[2, 2] = True
    assert features.distance_to(built)[2, 4] == pytest.approx(60)
    assert features.share_neighbours(built)[1, 1] == pytest.approx(1 / 8)
    assert features.share_neighbours(built)[2, 2] == 0
    assert np.isfinite(features.distance_to(np.zeros((5, 5), bool))).all()


def test_densities_add_up_to_the_ageb_total():
    grid = {"transform": from_origin(0, 300, 30, 30), "width": 10, "height": 10}
    ageb = _agebs(["3205600010001"], [(0, 0, 150, 300)], **{v: [500] for v in VARS})
    out = features.densities(ageb, grid)
    assert out["dens_pob"].sum() == pytest.approx(500)
    assert (out["dens_pob"][:, 5:] == 0).all()
    assert (out["dens_pob_cerca"] == out["dens_pob"][0, 0]).all()


def test_every_land_cover_code_has_a_class():
    codes = [c for _, group in load_yaml("land_cover.yaml").values() for c in group]
    assert len(codes) == len(set(codes))
    out = features.reclassify(np.array([[130, 190]]), np.array([[False, False]]))
    assert out.tolist() == [[4, 8]]


def test_state_code_is_not_confused_with_the_year(tmp_path, monkeypatch):
    monkeypatch.setattr(census, "RAW", tmp_path)
    (tmp_path / "ageb_2010").mkdir()
    for ent in ("01", "10", "20", "32"):
        (tmp_path / "ageb_2010" / f"resageburb_{ent}_2010_csv.zip").touch()
    for ent in ("01", "10", "20", "32"):
        assert census.raw_zip("ageb_2010", ent).name == f"resageburb_{ent}_2010_csv.zip"


def test_truncated_zip_is_rejected(tmp_path, monkeypatch):
    whole = io.BytesIO()
    with zipfile.ZipFile(whole, "w") as z:
        z.writestr("a.csv", "x" * 5000)
    monkeypatch.setattr(download, "RAW", tmp_path)
    monkeypatch.setattr(download, "MANIFEST", tmp_path / "raw_manifest.csv")
    monkeypatch.setattr(download, "_stream", lambda url: iter([whole.getvalue()[:-40]]))
    with pytest.raises(zipfile.BadZipFile):
        download.fetch({"path": "x/a.zip", "url": "u", "member": ""})
    assert not (tmp_path / "x" / "a.zip").exists()


def test_dictionary_is_not_read_as_data(tmp_path, monkeypatch):
    monkeypatch.setattr(census, "RAW", tmp_path)
    (tmp_path / "eic_2025").mkdir()
    with zipfile.ZipFile(tmp_path / "eic_2025" / "eic2025_csv_prloc50k_03.zip", "w") as z:
        z.writestr("a/FD_eic2025.csv", "cons,indicador\n" + "1,x\n" * 500)
        z.writestr("a/eic2025_03.csv", "CVEGEO,ESTIMADOR,OCUPVIVPAR\n030030001,Valor,5\n")
    assert census.read_table("eic_2025", "03")["cvegeo"].tolist() == ["030030001"]


def test_conapo_keys_recover_their_leading_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(census, "RAW", tmp_path)
    (tmp_path / "conapo_ageb").mkdir()
    rows = "CVE_ENT,CVE_AGEB,POB_TOT,ANIO\n1,100100010229,60,2000\n1,100100010233,40,2000\n"
    (tmp_path / "conapo_ageb" / "base_marginacion_ageb_00-10.csv").write_text(rows)
    totals = pd.DataFrame({"cve_loc": ["010010001"], **{v: [200.0] for v in VARS}})
    monkeypatch.setattr(census, "locality_totals", lambda year: totals)
    out = census.ageb_2000("01")
    assert out["cve_loc"].unique().tolist() == ["010010001"]
    assert out["ocupada"].tolist() == [60, 40]


def test_towns_mapped_for_the_first_time_are_not_growth(tmp_path):
    grid = {"transform": from_origin(0, 300, 30, 30), "width": 10, "height": 10}
    old_town, village = box(0, 0, 90, 90), box(150, 150, 240, 240)
    extension = box(90, 0, 120, 90)
    for year in features.COVER_YEAR.values():
        rasters.write(tmp_path / f"cobertura_{year}.tif", np.full((10, 10), 130, "uint8"), grid)
    maps = {2000: [("a", old_town)], 2010: [("a", old_town), ("a", extension)]}
    maps[2020] = maps[2025] = [*maps[2010], ("b", village)]
    for year, rows in maps.items():
        table = pd.DataFrame(rows, columns=["cve_loc", "geometry"])
        gpd.GeoDataFrame(table, crs=CRS).to_parquet(tmp_path / f"manzanas_{year}.parquet")
    built, unknown = features.built_maps(tmp_path, grid)
    assert (built[2010] & ~built[2000]).sum() == 3 and not unknown[2010].any()
    assert unknown[2020].sum() == 9 and (built[2020] & ~built[2010] & ~unknown[2020]).sum() == 0
    assert built[2025].sum() == 9 + 3 + 9 and not unknown[2025].any()

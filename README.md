# crec_urb

Predicts where Mexican localities with more than 100,000 inhabitants will grow, on a 30 m grid.
Extends Llamas-Valenzuela et al. (2024), *Research in Computing Science* 153(8), from Zacatecas-Guadalupe to the whole country.

## Run

Requires [uv](https://docs.astral.sh/uv/); it installs Python and the packages on first use.

```
uv run python scripts/run_all.py zacatecas_guadalupe   # pilot
uv run python scripts/run_all.py nacional              # every city
bash scripts/retrain_national.sh                       # second search for XGBoost and the U-Net
```

Downloads the original sources, builds the databases, tunes, trains and compares the models, maps growth to 2030 and
2035, and writes the report. Interrupted runs continue where they stopped. Any names from `config/areas.yaml` also work.

| | Pilot | National |
|---|---|---|
| Areas (cities) | 1 (2) | 81 (145) |
| Download | 1.2 GB | about 20 GB |

| Option | Effect |
|---|---|
| `--only STEP ...` | Some steps: `download`, `subdatabases`, `training`, `models`, `comparison`, `prediction`, `report`, `site` |
| `--rebuild` | Rebuild databases that are already finished |
| `--minutes N` | Tuning limit per model and variable set (default 30; there are 8 pairs) |
| `--evals N` | Most combinations per pair (default 50) |
| `--threads N` | Processor threads (default 4) |
| `--models NAME ...` | Only these: `svm`, `xgboost`, `red`, `unet` |
| `--retrain` | Repeat models that already have results, starting from their chosen settings |

Results: `notebooks/resultados.ipynb` and `assets/reporte_<area>/`. The PDF needs LaTeX with `latexmk`.

## Website

Static files in `frontend/`; the `site` step writes its maps to `frontend/mapas/`.

```
docker compose -f deployment/compose.yaml up -d --build site      # nginx, http://localhost:8080
uv run python -m http.server 8080 --directory frontend            # without Docker
```

On GitHub, `.github/workflows/pages.yml` publishes `frontend/` after every push to `main` (Settings > Pages > Source: GitHub Actions).

## Move to another computer

```
python scripts/pack.py                  # here: writes ../crec_urb.tar.gz; --with-raw adds the downloads
tar -xzf crec_urb.tar.gz && cd crec_urb # there
bash scripts/setup_linux.sh             # packages, GPU check and tests
```

## Outputs

| Path | Content |
|---|---|
| `data/raw/` | Original files, one folder per source |
| `config/raw_manifest.csv` | URL, date, size and SHA-256 of every raw file |
| `data/interim/<area>/` | One clean table or raster per theme and year |
| `data/interim/<area>/linaje.csv` | Raw sources behind each output |
| `data/processed/<area>/base_entrenamiento.parquet` | One row per unbuilt pixel and period |
| `data/processed/<area>/capas_<year>.tif` | The same variables as map layers |
| `models/<area>/<model>_<set>/` | Best parameters, metrics and every combination tried |
| `models/<area>/comparacion.csv`, `por_area.csv` | All models against "no change" and distance alone; by city |
| `models/<area>/predicciones.csv` | Built-up area and predicted growth per city |

## Models

SVM (`svm`), XGBoost (`xgboost`), a multilayer perceptron (`red`, MLP in the report) and a U-Net (`unet`), each with two variable sets:
`articulo` (the paper's) and `ampliado` (plus densities of the nearest inhabited AGEB).
Tuning uses 2000-2010 and holds out whole cities (3 km blocks when there are fewer than ten areas).
2010-2020 is only used for the final metrics.

PyTorch is installed for NVIDIA GPUs (CUDA 13.2). Without a GPU, use the smaller CPU build in every command:

```
uv run --no-group gpu --group cpu python scripts/run_all.py
```

## Configuration

| File | Content |
|---|---|
| `config/sources.yaml` | Download URLs |
| `config/areas.yaml` | Study areas, written by `pipelines/build_areas.py` |
| `config/area_names.yaml` | Common names for some areas |
| `config/census_variables.yaml` | Census columns used for each variable and year |
| `config/layer_types.yaml` | Labels used for each street and service type |
| `config/land_cover.yaml` | Land cover classes |
| `config/training_variables.csv` | Description, unit and source of each variable |

## Tests

```
uv run pytest
```

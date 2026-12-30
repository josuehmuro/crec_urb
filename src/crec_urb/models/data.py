import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ..features import BUILT_CLASS, SETS, VARIABLES
from ..paths import PROCESSED

TRAIN, TEST = "2000-2010", "2010-2020"
LAND_CLASSES = range(1, BUILT_CLASS + 1)


MANY_AREAS = 10  # from here on, whole cities are held out instead of 3 km blocks
KEYS = ["area", "bloque", "fila", "columna", "crece"]


def summary(areas, period):
    table = pd.concat([pd.read_csv(PROCESSED / a / "resumen.csv") for a in areas])
    return table[table["periodo"].eq(period)].set_index("area")


def load_period(areas, period, columns=VARIABLES, limit=None, seed=0):
    """Rows of one period. Above the limit, the same random share of every area; same rows on every call."""
    share = 1 if limit is None else min(1, limit / summary(areas, period)["candidatos"].sum())
    parts = []
    for a in areas:
        path = PROCESSED / a / "base_entrenamiento.parquet"
        part = pd.read_parquet(path, columns=[*KEYS, *columns], filters=[("periodo", "==", period)])
        part["area"] = part["area"].astype(str)
        parts.append(part if share == 1 else part.sample(frac=share, random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    out["area"] = out["area"].astype("category")
    return out


def outcome(table):
    return table["crece"].to_numpy(bool)


def groups(table):
    """What must stay together when splitting or resampling: whole cities, or 3 km blocks when there are few."""
    if table["area"].nunique() >= MANY_AREAS:
        return table["area"].astype(str)
    return table["area"].astype(str) + "_" + table["bloque"].astype(str)


def folds(table, n, seed=0):
    """Fold number per row."""
    areas = table["area"].astype(str)
    if areas.nunique() >= MANY_AREAS:
        # Largest cities first, each to the fold with least growth so far
        growth = pd.Series(outcome(table)).groupby(areas.to_numpy()).sum().sort_values(ascending=False)
        load, fold = np.zeros(n), {}
        for area, pixels in growth.items():
            fold[area] = int(load.argmin())
            load[fold[area]] += pixels
        return areas.map(fold).to_numpy("int8")
    split = StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(table, outcome(table), groups(table))
    out = np.empty(len(table), "int8")
    for k, (_, test) in enumerate(split):
        out[test] = k
    return out


class Encoder:
    """Turns raw variables into model inputs. Means and deviations come from the training rows only."""

    def __init__(self, variable_set):
        self.variables = SETS[variable_set]
        self.scaled = [v for v in self.variables if v not in ("uso_suelo", "orientacion")]
        self.names = [
            *self.scaled,
            "orientacion_sen",
            "orientacion_cos",
            *(f"uso_suelo_{c}" for c in LAND_CLASSES),
        ]

    def _raw(self, columns):
        skewed = ("dist_", "dens_")
        return np.stack(
            [np.log1p(columns[v]) if v.startswith(skewed) else np.asarray(columns[v]) for v in self.scaled], axis=-1
        ).astype("float32")

    def fit(self, columns):
        raw = self._raw(columns)
        self.mean = raw.mean(axis=0, dtype="float64").astype("float32")
        self.std = raw.std(axis=0, dtype="float64").astype("float32")
        self.std[self.std == 0] = 1
        return self

    def transform(self, columns):
        aspect = np.asarray(columns["orientacion"], "float32")
        flat, rad = aspect < 0, np.radians(aspect)
        land = np.asarray(columns["uso_suelo"])
        extra = [np.where(flat, 0, np.sin(rad)), np.where(flat, 0, np.cos(rad)), *(land == c for c in LAND_CLASSES)]
        scaled = (self._raw(columns) - self.mean) / self.std
        return np.concatenate([scaled, np.stack(extra, axis=-1).astype("float32")], axis=-1)

    def to_dict(self):
        return {"variables": self.variables, "media": self.mean.tolist(), "desviacion": self.std.tolist()}

import shutil

import numpy as np
from sklearn.metrics import average_precision_score

from ..paths import PROCESSED
from . import data
from .unet import load_maps

MAX_ROWS = 2_000_000  # per period; the pilot stays below, the national run is sampled
EVAL_ROWS = 60_000  # per fold, while tuning
CUT_ROWS = 50_000  # per fold, to choose the cut-off
CACHE = PROCESSED / "cache"


def clear_cache():
    shutil.rmtree(CACHE, ignore_errors=True)
    CACHE.mkdir(parents=True, exist_ok=True)


def encoded(encoder, area, year):
    """Model inputs of one map: channels x rows x columns."""
    return np.moveaxis(encoder.transform(load_maps(area, year)), -1, 0).astype("float16")


def on_disk(encoder, area, year):
    """Same, read from disk as needed so that a national run fits in memory."""
    path = CACHE / f"{area}_{year}.npy"
    np.save(path, encoded(encoder, area, year))
    return np.load(path, mmap_mode="r")


class TableTask:
    """Pixels as rows, for the SVM, XGBoost and the fully connected network."""

    def __init__(self, areas, variable_set, n_folds):
        self.areas = areas
        self.train, self.test = (data.load_period(areas, p, limit=MAX_ROWS) for p in (data.TRAIN, data.TEST))
        self.y, self.y_test = data.outcome(self.train), data.outcome(self.test)
        self.fold, self.n_folds = data.folds(self.train, n_folds), n_folds
        self.encoder = data.Encoder(variable_set).fit(self.train)
        self.x = self.encoder.transform(self.train)

    def _fold_scores(self, model, k, rows):
        learn = self.fold != k
        return model.fit(self.x[learn], self.y[learn]).predict(self.x[rows])

    def _held_out(self, build, size, tuning):
        """(outcomes, scores) for a random sample of each fold, from models that never saw it."""
        rng, out = np.random.default_rng(0), []
        for k in range(self.n_folds):
            rows = np.flatnonzero(self.fold == k)
            rows = rng.choice(rows, min(size, len(rows)), replace=False)
            out.append((self.y[rows], self._fold_scores(build(tuning=tuning), k, rows)))
        return out

    def cross_validate(self, build):
        return [average_precision_score(y, s) for y, s in self._held_out(build, EVAL_ROWS, True)]

    def held_out_scores(self, build):
        return [np.concatenate(a) for a in zip(*self._held_out(build, CUT_ROWS, False))]

    def fit_final(self, build):
        return build(tuning=False).fit(self.x, self.y)

    def predict_test(self, model):
        return model.predict(self.encoder.transform(self.test))


class MapTask:
    """Whole maps, for the U-Net. Scored on the same test rows as TableTask."""

    def __init__(self, areas, variable_set, n_folds):
        self.areas = areas
        sample = data.load_period(areas, data.TRAIN, limit=MAX_ROWS)
        self.encoder = data.Encoder(variable_set).fit(sample)
        self.names = self.encoder.names
        self.train = data.load_period(areas, data.TRAIN, columns=[])
        self.test = data.load_period(areas, data.TEST, columns=[], limit=MAX_ROWS)
        self.y, self.y_test = data.outcome(self.train), data.outcome(self.test)
        self.fold, self.n_folds = data.folds(self.train, n_folds), n_folds
        clear_cache()
        self.maps = {a: on_disk(self.encoder, a, data.TRAIN[:4]) for a in areas}
        self.place = self.train[["fila", "columna"]].to_numpy()
        self.rows = {a: np.flatnonzero(self.train["area"].eq(a)) for a in areas}

    def _images(self, keep):
        """(inputs, outcome, rows to learn from, their positions) per area."""
        images = []
        for a in self.areas:
            rows = self.rows[a][keep[self.rows[a]]]
            if not len(rows):
                continue
            place = self.place[rows]
            y, w = (np.zeros(self.maps[a].shape[1:], bool) for _ in range(2))
            y[tuple(place.T)], w[tuple(place.T)] = self.y[rows], True
            images.append((self.maps[a], y, w, place))
        return images

    def _at(self, model, year, table, keep=None):
        """Scores at the given rows; keep = only predict maps that contain rows of interest."""
        out = np.full(len(table), np.nan, "float32")
        place = self.place if table is self.train else table[["fila", "columna"]].to_numpy()
        for a in self.areas:
            rows = np.flatnonzero(table["area"].eq(a) if keep is None else table["area"].eq(a) & keep)
            if len(rows):
                maps = self.maps[a] if year == data.TRAIN[:4] else encoded(self.encoder, a, year)
                out[rows] = model.predict(maps)[tuple(place[rows].T)]
        return out

    def _held_out(self, build, tuning):
        out = []
        for k in range(self.n_folds):
            model = build(tuning=tuning).fit(self._images(self.fold != k), self.names)
            rows = self.fold == k
            out.append((self.y[rows], self._at(model, data.TRAIN[:4], self.train, rows)[rows]))
        return out

    def cross_validate(self, build):
        return [average_precision_score(y, s) for y, s in self._held_out(build, True)]

    def held_out_scores(self, build):
        return [np.concatenate(a) for a in zip(*self._held_out(build, False))]

    def fit_final(self, build):
        return build(tuning=False).fit(self._images(np.ones(len(self.y), bool)), self.names)

    def predict_test(self, model):
        return self._at(model, data.TEST[:4], self.test)

import numpy as np
import pandas as pd
import pytest
from hyperopt.pyll.stochastic import sample
from sklearn.metrics import average_precision_score, roc_auc_score

from crec_urb.features import VARIABLES
from crec_urb.models import data, metrics
from crec_urb.models.tabular import SVM, Boosting, Network, balanced_sample
from crec_urb.models.unet import UNet

RNG = np.random.default_rng(0)


def _columns(n):
    out = {v: RNG.uniform(0, 100, n) for v in VARIABLES}
    out["uso_suelo"] = RNG.integers(1, 8, n)
    return out


def test_a_block_never_sits_in_two_folds():
    n = 5000
    table = pd.DataFrame({"area": "a", "bloque": RNG.integers(0, 40, n), "crece": RNG.random(n) < 0.1})
    table["fold"] = data.folds(table, 3)
    assert table.groupby("bloque")["fold"].nunique().max() == 1
    assert table["fold"].nunique() == 3


def test_with_many_cities_a_city_never_sits_in_two_folds():
    n = 8000
    area = RNG.choice([f"c{i}" for i in range(15)], n, p=np.arange(1, 16) / 120)
    table = pd.DataFrame({"area": area, "bloque": RNG.integers(0, 40, n), "crece": RNG.random(n) < 0.1})
    table["fold"] = data.folds(table, 3)
    assert table.groupby("area")["fold"].nunique().max() == 1
    growth = table.groupby("fold")["crece"].sum()
    assert len(growth) == 3 and growth.max() < 1.3 * growth.min()


def test_encoder_uses_training_statistics_only():
    train, other = _columns(500), _columns(500)
    enc = data.Encoder("ampliado").fit(train)
    before = enc.mean.copy()
    out = enc.transform(other)
    assert out.shape == (500, len(enc.names)) and np.isfinite(out).all()
    assert (enc.mean == before).all()
    assert np.allclose(enc.transform(train)[:, : len(enc.scaled)].mean(0), 0, atol=1e-3)


def test_encoder_gives_flat_ground_no_direction():
    cols = _columns(2)
    cols["orientacion"] = np.array([-1.0, 90.0])
    enc = data.Encoder("articulo").fit(_columns(50))
    out = enc.transform(cols)[:, [enc.names.index("orientacion_sen"), enc.names.index("orientacion_cos")]]
    assert out == pytest.approx(np.array([[0, 0], [1, 0]]), abs=1e-6)


def test_metrics_by_hand():
    out = metrics.evaluate([1, 1, 0, 0, 0], np.array([0.9, 0.2, 0.8, 0.1, 0.0]), 0.5)
    assert (out["precision"], out["recall"], out["f1"]) == (0.5, 0.5, 0.5)
    assert out["figura_merito"] == pytest.approx(1 / 3)
    assert out["exactitud"] == pytest.approx(3 / 5)


def test_bootstrap_agrees_with_the_plain_score():
    y = RNG.random(20_000) < 0.05
    score = y + RNG.normal(0, 0.7, len(y))
    draws = metrics.bootstrap_pr_auc(y, {"m": score}, RNG.integers(0, 200, len(y)), rounds=60)["m"]
    assert draws.mean() == pytest.approx(average_precision_score(y, score), abs=0.01)


def test_tied_scores_do_not_depend_on_row_order():
    rng = np.random.default_rng(1)
    y = rng.random(5000) < 0.1
    score = rng.integers(0, 8, len(y)) + 2.0 * y
    for order in (np.argsort(y, kind="stable"), np.argsort(~y, kind="stable")):
        one_block = metrics.bootstrap_pr_auc(y[order], {"m": score[order]}, np.zeros(len(y)), rounds=1)["m"]
        assert one_block[0] == pytest.approx(average_precision_score(y, score))
    assert metrics.evaluate([1, 1, 0, 0], np.array([3.0, 1.0, 1.0, 1.0]), 2)["acierto_k"] == pytest.approx(2 / 3)


def test_undersampling_levels_the_classes():
    y = RNG.random(10_000) < 0.05
    assert y[balanced_sample(y, 400, RNG)].mean() == 0.5


@pytest.mark.parametrize("cls", [SVM, Boosting, Network])
def test_tabular_models_learn_a_simple_rule(cls):
    x = RNG.normal(size=(6000, 5)).astype("float32")
    y = x[:, 0] + 0.5 * x[:, 1] > 1
    params = {
        "svm": {"C": 1.0, "kernel": {"kernel": "rbf", "gamma": 0.1}},
        "xgboost": {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.2},
        "red": {"nodos": [32, 16], "dropout": 0, "lr": 1e-2, "weight_decay": 0, "epocas": 20, "peso_positivos": 1},
    }[cls.name]
    model = cls(params, threads=2, tuning=True).fit(x[:5000], y[:5000])
    assert roc_auc_score(y[5000:], model.predict(x[5000:])) > 0.97


@pytest.mark.parametrize("cls", [SVM, Boosting, Network, UNet])
def test_every_sampled_combination_builds_a_model(cls):
    for seed in range(10):
        cls(sample(cls.space(), rng=np.random.default_rng(seed)), threads=2)


UNET = {
    **{"profundidad": 2, "filtros": 8, "dropout": 0, "lr": 5e-3},
    **{"weight_decay": 0, "pasos": 40, "peso_positivos": 1, "recorte": 64},
}


def test_flips_keep_slope_direction_consistent():
    model = UNet(UNET, threads=2)
    model.sin, model.cos = 0, 1
    east, south = np.meshgrid(np.arange(32.0), np.arange(32.0))
    x = np.stack([np.ones((32, 32)), np.ones((32, 32)), east, south]).astype("float32")
    weight = np.ones((32, 32), "float32")
    images, model.share = [(x, weight, weight, np.argwhere(weight))], [1.0]
    seen = set()
    for i in range(20):
        out = model._batch(images, np.random.default_rng(i), 32, 1)[0][0].numpy()
        goes_east, goes_south = out[2, 0, -1] > out[2, 0, 0], out[3, -1, 0] > out[3, 0, 0]
        assert (out[0, 0, 0] == 1) == goes_east and (out[1, 0, 0] == 1) == goes_south
        seen.add((goes_east, goes_south))
    assert len(seen) == 4


def test_unet_learns_and_keeps_the_map_shape():
    names = ["a", "orientacion_sen", "orientacion_cos"]
    x = np.zeros((3, 150, 610), "float32")
    x[0] = np.repeat(np.repeat(RNG.normal(size=(15, 61)), 10, 0), 10, 1)
    y = x[0] > 0.8
    everywhere = np.ones_like(y)
    model = UNet(UNET, threads=2).fit([(x.astype("float16"), y, everywhere, np.argwhere(everywhere))], names)
    out = model.predict(x)
    assert out.shape == y.shape
    assert roc_auc_score(y.ravel(), out.ravel()) > 0.95

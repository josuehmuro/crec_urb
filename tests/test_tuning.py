import importlib.util

import numpy as np
import pytest
import torch
from hyperopt import hp, space_eval
from hyperopt.pyll.stochastic import sample

from crec_urb.models.device import pick_device
from crec_urb.models.tabular import SVM
from crec_urb.models.unet import UNet
from crec_urb.paths import ROOT

spec = importlib.util.spec_from_file_location("train_models", ROOT / "pipelines" / "train_models.py")
train_models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_models)


class Stub:
    def __init__(self, params, tuning, **options):
        self.x = params["x"]

    @staticmethod
    def space(device="cpu", areas=1):
        return {"x": hp.uniform("x", 0, 1)}


class StubTask:
    areas = ["a"]

    def __init__(self, stop_after=None):
        self.calls, self.stop_after = 0, stop_after

    def cross_validate(self, build):
        if self.calls == self.stop_after:
            raise KeyboardInterrupt
        self.calls += 1
        return [1 - abs(build(tuning=True).x - 0.3)] * 3


def test_interrupted_search_continues(tmp_path):
    first, second = StubTask(stop_after=6), StubTask()
    with pytest.raises(KeyboardInterrupt):
        train_models.tune(Stub, first, tmp_path, 20, 0, {"device": "cpu"})
    best, tried = train_models.tune(Stub, second, tmp_path, 20, 0, {"device": "cpu"})
    assert tried >= 20
    assert second.calls <= 15
    assert best["x"] == pytest.approx(0.3, abs=0.1)


def test_repeated_search_starts_from_the_chosen_settings(tmp_path):
    (tmp_path / "parametros.json").write_text('{"x": 0.3}', encoding="utf-8")
    best, tried = train_models.tune(Stub, StubTask(), tmp_path, 3, 0, {"device": "cpu"})
    assert (best["x"], tried) == (0.3, 3)


def test_known_settings_count_as_tries(tmp_path):
    class Two(Stub):
        @staticmethod
        def known(params, device, areas):
            return [params, {"x": 0.4}]

    (tmp_path / "parametros.json").write_text('{"x": 0.3}', encoding="utf-8")
    task = StubTask()
    train_models.tune(Two, task, tmp_path, 2, 0, {"device": "cpu"})
    assert task.calls == 2


def test_each_set_of_limits_has_its_own_search(tmp_path):
    train_models.tune(Stub, StubTask(), tmp_path, 3, 0, {"device": "cpu"})

    class Wider(Stub):
        @staticmethod
        def space(device="cpu", areas=1):
            return {"x": hp.uniform("x", 0, 2)}

    task = StubTask()
    train_models.tune(Wider, task, tmp_path, 3, 0, {"device": "cpu"})
    assert task.calls == 3 and len(list(tmp_path.glob("busqueda_*.pkl"))) == 2


def test_known_unet_settings_fit_the_national_search():
    params = {"dropout": 0.14, "filtros": 64, "lr": 5.6e-4, "pasos": 1000.0, "peso_positivos": 2.4,
              "profundidad": 2, "recorte": 256, "weight_decay": 9.4e-6}
    space = UNet.space("cuda", 81)
    points = train_models.starting_points(space, UNet.known(params, "cuda", 81))
    assert [space_eval(space, p) for p in points] == [params, {**params, "pasos": 3000.0}]
    assert len(train_models.starting_points(UNet.space("cuda"), UNet.known(params, "cuda", 1))) == 1
    assert train_models.starting_points(SVM.space(), [{"C": 1.0, "kernel": {"kernel": "linear"}}]) == []


def test_failed_combination_does_not_stop_the_search(tmp_path):
    task = StubTask()
    good = task.cross_validate
    errors = {2: ValueError("bad combination"), 4: torch.OutOfMemoryError("CUDA out of memory")}

    def sometimes(build):
        if task.calls in errors:
            task.calls += 1
            raise errors[task.calls - 1]
        return good(build)

    task.cross_validate = sometimes
    _, tried = train_models.tune(Stub, task, tmp_path, 7, 0, {"device": "cpu"})
    assert tried == 5


def test_unusable_gpu_falls_back_to_cpu(monkeypatch):
    def broken(self):
        raise RuntimeError("CUDA error: no kernel image is available for execution on the device")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.nn.Conv2d, "cuda", broken)
    device, reason = pick_device()
    assert device == "cpu" and "no kernel image" in reason


def test_the_unet_search_grows_with_a_gpu():
    largest = {}
    for where in (("cpu", 1), ("cuda", 1), ("cuda", 81)):
        tries = [sample(UNet.space(*where), rng=np.random.default_rng(i)) for i in range(30)]
        largest[where] = [max(t[k] for t in tries) for k in ("filtros", "profundidad", "recorte")]
    assert largest == {("cpu", 1): [16, 3, 128], ("cuda", 1): [64, 4, 256], ("cuda", 81): [96, 4, 256]}

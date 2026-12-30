"""Tune, train and evaluate the models. Tuning only sees 2000-2010; 2010-2020 is only used for the final metrics."""
import argparse
import hashlib
import json
import sys
import time
from functools import partial

import numpy as np
import pandas as pd
import torch
from hyperopt import STATUS_FAIL, STATUS_OK, fmin, space_eval, tpe
from hyperopt.fmin import generate_trials_to_calculate
from hyperopt.pyll import as_apply

from crec_urb.features import SETS
from crec_urb.models import metrics
from crec_urb.models.device import pick_device
from crec_urb.models.tabular import SVM, Boosting, Network
from crec_urb.models.tasks import MapTask, TableTask
from crec_urb.models.unet import UNet
from crec_urb.paths import PROCESSED, ROOT, resolve_areas, run_name

MODELS = {m.name: m for m in (SVM, Boosting, Network, UNet)}


def plain(value):
    """Numpy and tuple values -> JSON types."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def starting_points(space, known):
    """Settings in hyperopt's format, where a choice is its position. Nested choices (svm, red) are left out."""
    points = []
    for params in known:
        point = {}
        for key, node in space.items():
            value = params.get(key)
            if node.name == "switch":
                choices = [o.obj for o in node.pos_args[1:] if o.name == "literal"]
                value = choices.index(value) if value in choices else None
            point[key] = value
        if None not in point.values() and point not in points:
            points.append(point)
    return points


def tune(cls, task, folder, evals, minutes, options):
    """Search with hyperopt. Progress is saved after every trial, so an interrupted search continues."""
    where, start = (options["device"], len(task.areas)), time.time()
    space = cls.space(*where)

    def objective(params):
        begin = time.time()
        try:
            scores = task.cross_validate(lambda tuning: cls(params, tuning=tuning, **options))
        except (ValueError, FloatingPointError, torch.OutOfMemoryError) as e:
            print(f"  {time.time() - start:6.0f} s  skipped: {str(e)[:100]}", flush=True)
            if isinstance(e, torch.OutOfMemoryError):
                torch.cuda.empty_cache()
            return {"status": STATUS_FAIL, "error": str(e)}
        print(f"  {time.time() - start:6.0f} s  PR-AUC {np.mean(scores):.4f}  {plain(params)}", flush=True)
        seconds = time.time() - begin
        return {"status": STATUS_OK, "loss": -np.mean(scores), "por_grupo": plain(scores), "segundos": seconds}

    # The limits depend on the device and the number of areas, and searches with other limits cannot share a file
    saved = folder / f"busqueda_{hashlib.sha256(str(as_apply(space)).encode()).hexdigest()[:8]}.pkl"
    done = len(pd.read_pickle(saved)) if saved.exists() else 0
    before, trials, most = folder / "parametros.json", None, evals
    if not done:
        chosen = json.loads(before.read_text(encoding="utf-8")) if before.exists() else None
        known = getattr(cls, "known", lambda params, *_: [params])(chosen, *where) if chosen else []
        points = starting_points(space, known)[: evals - 1]  # it also needs at least one new combination
        trials, most = generate_trials_to_calculate(points), evals - len(points)  # hyperopt adds them to the most
    if done < evals:
        limit = {"timeout": minutes * 60} if minutes else {}
        search = partial(tpe.suggest, n_startup_jobs=getattr(cls, "random_tries", 20))
        fmin(
            objective, space, search, most, trials=trials, trials_save_file=str(saved),
            rstate=np.random.default_rng(done), show_progressbar=False, verbose=False, **limit,
        )
    trials = pd.read_pickle(saved)
    ok = [t for t in trials.trials if t["result"]["status"] == STATUS_OK]
    rows = []
    for t in ok:
        values = {k: v[0] for k, v in t["misc"]["vals"].items() if v}
        summary = {"intento": t["tid"] + 1, "pr_auc": -t["result"]["loss"], "segundos": t["result"]["segundos"]}
        rows.append(summary | plain(space_eval(space, values)))
    pd.DataFrame(rows).sort_values("pr_auc", ascending=False).to_csv(folder / "busqueda.csv", index=False)
    best = min(ok, key=lambda t: t["result"]["loss"])
    return space_eval(space, {k: v[0] for k, v in best["misc"]["vals"].items() if v}), len(ok)


def run(cls, task, name, variable_set, args, options):
    folder = ROOT / "models" / name / f"{cls.name}_{variable_set}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "metricas.json"
    earlier = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if earlier and not args.retrain:
        before = earlier.get("areas", task.areas)
        if sorted(before) != sorted(task.areas):
            sys.exit(f"{folder} holds results for other areas ({', '.join(before)}); choose another --name")
        print(f"== {folder.name}: already trained", flush=True)
        return
    print(f"== {folder.name}", flush=True)
    params, tried = tune(cls, task, folder, args.evals, args.minutes, options)

    def build(tuning):
        return cls(params, tuning=tuning, **options)

    y_held, held_out = task.held_out_scores(build)
    threshold = metrics.best_threshold(y_held, held_out)
    model = task.fit_final(build)
    score = task.predict_test(model)

    result = {
        "modelo": cls.name,
        "variables": variable_set,
        "areas": list(task.areas),
        "combinaciones_probadas": tried,
        "dispositivo": options["device"],
        "ajustes": earlier.get("ajustes", 1) + 1 if earlier else 1,
        "ajuste_2000_2010": metrics.evaluate(y_held, held_out, threshold),
        "validacion_2010_2020": metrics.evaluate(task.y_test, score, threshold),
    }
    model.save(folder / cls.file)
    (folder / "parametros.json").write_text(json.dumps(plain(params), indent=2), encoding="utf-8")
    (folder / "escala.json").write_text(json.dumps(task.encoder.to_dict(), indent=2), encoding="utf-8")
    table = task.test[["area", "fila", "columna"]].assign(puntaje=score)
    (PROCESSED / name).mkdir(parents=True, exist_ok=True)
    table.to_parquet(PROCESSED / name / f"puntaje_validacion_{folder.name}.parquet", index=False)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"   validation PR-AUC {result['validacion_2010_2020']['pr_auc']:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("areas", nargs="+")
    p.add_argument("--name", help="folder for the results; default: the area, or nacional")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    p.add_argument("--evals", type=int, default=50, help="most combinations to try per model")
    p.add_argument("--minutes", type=float, default=30, help="tuning limit per model and variable set; 0 = no limit")
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["cuda", "cpu"], help="default: the GPU if it works")
    p.add_argument("--retrain", action="store_true", help="repeat models that already have results")
    args = p.parse_args()

    areas = resolve_areas(args.areas)
    name = args.name or run_name(areas)
    device, detail = (args.device, "chosen by hand") if args.device else pick_device()
    print(f"device: {device} ({detail})", flush=True)
    options = {"threads": args.threads, "device": device}
    for variable_set in args.sets:
        tasks = {}
        for key in args.models:
            kind = MapTask if key == "unet" else TableTask
            if kind not in tasks:
                tasks = {kind: kind(areas, variable_set, args.folds)}
            run(MODELS[key], tasks[kind], name, variable_set, args, options)


if __name__ == "__main__":
    main()

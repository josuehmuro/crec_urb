import runpy
import subprocess
import sys

from test_tuning import train_models

from crec_urb.paths import ROOT


def test_run_all_passes_options_the_training_step_understands(monkeypatch):
    commands = []

    def record(command, cwd):
        commands.append([str(c) for c in command])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", record)
    argv = ["run_all.py", "zacatecas_guadalupe", "--minutes", "5", "--evals", "9", "--threads", "2", "--retrain"]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(ROOT / "scripts" / "run_all.py"))
    assert len(commands) == 8 and all((ROOT / c[1]).exists() for c in commands)

    seen = []
    monkeypatch.setattr(train_models, "TableTask", lambda *a: "table")
    monkeypatch.setattr(train_models, "MapTask", lambda *a: "map")
    record_run = lambda cls, task, _, kind, args, __: seen.append((cls.name, task, kind, args))  # noqa: E731
    monkeypatch.setattr(train_models, "run", record_run)
    training = next(c for c in commands if "train_models" in c[1])
    monkeypatch.setattr(sys, "argv", training[1:])
    train_models.main()
    assert len(seen) == 8
    assert {(m, t) for m, t, *_ in seen} == {("svm", "table"), ("xgboost", "table"), ("red", "table"), ("unet", "map")}
    args = seen[0][3]
    assert (args.minutes, args.evals, args.threads, args.retrain) == (5, 9, 2, True)

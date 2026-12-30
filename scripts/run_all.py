"""Rebuild everything from the original sources. Finished downloads and trained models are skipped."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = {
    "download": "scripts/download_raw.py",
    "subdatabases": "pipelines/build_subdatabases.py",
    "training": "pipelines/build_training.py",
    "models": "pipelines/train_models.py",
    "comparison": "pipelines/compare_models.py",
    "prediction": "pipelines/predict.py",
    "report": "pipelines/build_report.py",
    "site": "pipelines/build_site.py",
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "areas", nargs="*", default=["zacatecas_guadalupe"], help='keys in config/areas.yaml, or "nacional" for all of them'
)
parser.add_argument("--only", nargs="+", choices=STEPS, default=list(STEPS), help="run just these steps")
parser.add_argument("--rebuild", action="store_true", help="rebuild databases that are already finished")
tuning = parser.add_argument_group("model options")
tuning.add_argument("--minutes", default="30", help="tuning limit for each of the 8 model and variable set pairs")
tuning.add_argument("--evals", default="50", help="most combinations to try for each pair")
tuning.add_argument("--threads", default="4")
tuning.add_argument("--models", nargs="+", help="svm, xgboost, red, unet; default: all")
tuning.add_argument("--retrain", action="store_true", help="repeat models that already have results")
args = parser.parse_args()
options = ["--minutes", args.minutes, "--evals", args.evals, "--threads", args.threads]
options += ["--retrain"] if args.retrain else []
options += ["--models", *args.models] if args.models else []

for step in (s for s in STEPS if s in args.only):
    print(f"== {step}", flush=True)
    start = time.time()
    extra = list(options) if step == "models" else []
    extra += ["--rebuild"] if args.rebuild and step in ("subdatabases", "training") else []
    code = subprocess.run([sys.executable, ROOT / STEPS[step], *args.areas, *extra], cwd=ROOT).returncode
    if code:
        sys.exit(f"{step} failed; fix the error and run the same command again")
    print(f"== {step} done in {time.time() - start:.0f} s", flush=True)

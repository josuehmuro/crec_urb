import re

import pandas as pd

from crec_urb.features import VARIABLES
from crec_urb.paths import ROOT, load_yaml

ALLOWED = re.compile(r"[a-z0-9_.-]+")
STANDARD = {"README.md"}
SKIP = {".venv", ".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}


def _paths(folder):
    for p in folder.iterdir():
        if p.name in SKIP:
            continue
        yield p
        if p.is_dir():
            yield from _paths(p)


def test_files_and_folders_are_linux_friendly():
    assert [str(p) for p in _paths(ROOT) if p.name not in STANDARD and not ALLOWED.fullmatch(p.name)] == []


def test_variables_and_columns_are_linux_friendly():
    names = [*VARIABLES, *load_yaml("areas.yaml"), *load_yaml("sources.yaml")["sources"]]
    for path in (ROOT / "data").rglob("*.csv"):
        if "raw" not in path.parts:
            names += list(pd.read_csv(path, nrows=0).columns)
    for path in (ROOT / "data").rglob("*.parquet"):
        names += pd.read_parquet(path, engine="pyarrow").columns.tolist()
    assert [n for n in names if not ALLOWED.fullmatch(n)] == []


def test_download_addresses_have_no_accents():
    sources = load_yaml("sources.yaml")["sources"].values()
    parts = [s.get(k, "") for s in sources for k in ("url", "member", "filename")]
    assert [p for p in parts if not p.isascii()] == []

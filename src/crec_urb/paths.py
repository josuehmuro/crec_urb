from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
MANIFEST = CONFIG / "raw_manifest.csv"


def load_yaml(name):
    return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))


def resolve_areas(names):
    """Area names as given; "nacional" means every area in config/areas.yaml."""
    known = load_yaml("areas.yaml")
    names = list(known) if "nacional" in names else list(names)
    if unknown := set(names) - set(known):
        raise SystemExit(f"unknown areas: {sorted(unknown)}. Options: nacional, {', '.join(known)}")
    return names


def run_name(areas):
    """Folder for models trained on these areas."""
    if len(areas) == 1:
        return areas[0]
    return "nacional" if set(areas) == set(load_yaml("areas.yaml")) else "varias"


def load_states():
    return pd.read_csv(CONFIG / "states.csv", dtype=str).set_index("cve_ent")

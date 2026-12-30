"""Usage: python scripts/download_raw.py AREA [AREA ...]. "nacional" downloads every area."""
import sys

from crec_urb.download import download
from crec_urb.paths import load_yaml, resolve_areas

known = load_yaml("areas.yaml")
sys.exit(1 if download([known[n] for n in resolve_areas(sys.argv[1:])]) else 0)

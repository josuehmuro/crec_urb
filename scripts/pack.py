"""Pack the project to move it to another computer. Usage: python scripts/pack.py [--with-raw]"""
import argparse
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".venv", ".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".claude"}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--with-raw", action="store_true", help="include data/raw, to save downloads")
args = parser.parse_args()


def keep(info):
    parts = Path(info.name).parts[1:]
    if SKIP & set(parts) or info.name.endswith(".part"):
        return None
    if parts and parts[0] == "data" and not (args.with_raw and parts[:2] in (("data",), ("data", "raw"))):
        return None
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o755 if info.isdir() or info.name.endswith(".sh") else 0o644
    return info


target = ROOT.parent / f"crec_urb{'_with_raw' if args.with_raw else ''}.tar.gz"
with tarfile.open(target, "w:gz", compresslevel=1 if args.with_raw else 6) as tar:
    tar.add(ROOT, arcname="crec_urb", filter=keep)
print(f"{target} ({target.stat().st_size / 1e6:.1f} MB)")

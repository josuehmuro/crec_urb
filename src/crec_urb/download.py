import csv
import hashlib
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import requests

from .paths import MANIFEST, RAW, load_states, load_yaml

FIELDS = ["source", "title", "publisher", "url", "member", "path", "bytes", "sha256", "downloaded_at"]
MAGIC = {".zip": (b"PK",), ".tif": (b"II*\0", b"MM\0*", b"II+\0")}
CHUNK = 1 << 20
_lock = threading.Lock()


class RangeFile:
    """Seekable remote file, used to read a zip index without fetching the archive."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        if "Content-Range" not in r.headers:
            raise OSError(f"the server did not return the file: {url}")
        self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.pos + n, self.size)
        if end <= self.pos:
            return b""
        r = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"}, timeout=120)
        r.raise_for_status()
        self.pos = end
        return r.content


def _stream(url):
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        expected, received = int(r.headers.get("Content-Length", 0)), 0
        for chunk in r.iter_content(CHUNK):
            received += len(chunk)
            yield chunk
    if expected and "Content-Encoding" not in r.headers and received != expected:
        raise OSError(f"incomplete download: {received} of {expected} bytes")


def _stream_member(url, member):
    remote = RangeFile(url)
    info = next(i for i in zipfile.ZipFile(remote).infolist() if i.filename.endswith(member))
    remote.seek(info.header_offset)
    name_len, extra_len = struct.unpack("<HH", remote.read(30)[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    inflate = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    headers = {"Range": f"bytes={start}-{start + info.compress_size - 1}"}
    crc = 0
    with requests.get(url, headers=headers, stream=True, timeout=120) as r:
        r.raise_for_status()
        for chunk in r.iter_content(CHUNK):
            data = inflate.decompress(chunk) if inflate else chunk
            crc = zlib.crc32(data, crc)
            yield data
        if inflate:
            tail = inflate.flush()
            crc = zlib.crc32(tail, crc)
            yield tail
    if crc != info.CRC:
        raise OSError(f"CRC mismatch in {member}")


def jobs_for(area):
    states, out = load_states(), []
    for key, src in load_yaml("sources.yaml")["sources"].items():
        if src["scope"] == "areas":  # only pipelines/build_areas.py needs it
            contexts = [{}] if area.get("national_limits") else []
        elif src["scope"] == "national":
            contexts = [{}]
        elif src["scope"] == "state":
            contexts = [
                {"ent": e, "slug": states.mg_slug[e], "ccu": states.ccu_path[e]} for e in area["states"]
            ]
        else:
            contexts = [{"tile": t, "archive": a} for t, a in area["glc_tiles"].items()]
        for ctx in contexts:
            url = src["url"].format(**ctx)
            member = src.get("member", "").format(**ctx)
            name = member or src.get("filename", url.rsplit("/", 1)[-1]).format(**ctx)
            out.append(
                {
                    "source": key,
                    "title": src["title"],
                    "publisher": src.get("publisher", "INEGI"),
                    "url": url,
                    "member": member,
                    "path": f"{key}/{name.lower()}",
                }
            )
    return out


def read_manifest():
    if not MANIFEST.exists():
        return {}
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        return {r["path"]: r for r in csv.DictReader(f)}


def _record(row):
    with _lock:
        rows = read_manifest() | {row["path"]: row}
        with MANIFEST.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows[k] for k in sorted(rows))


def fetch(job):
    target = RAW / job["path"]
    known = read_manifest().get(job["path"])
    if target.exists() and known:
        return f"cached  {job['path']}"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    sha, size, head = hashlib.sha256(), 0, b""
    stream = _stream_member(job["url"], job["member"]) if job["member"] else _stream(job["url"])
    with part.open("wb") as f:
        for chunk in stream:
            head = head or chunk[:4]
            f.write(chunk)
            sha.update(chunk)
            size += len(chunk)
    # INEGI answers 200 with an HTML page when a file does not exist
    if target.suffix in MAGIC and not head.startswith(MAGIC[target.suffix]):
        part.unlink()
        raise OSError(f"not a {target.suffix} file: {job['url']}")
    if target.suffix == ".zip":
        with zipfile.ZipFile(part):  # fails if the end of the file is missing
            pass
    part.replace(target)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _record(job | {"bytes": size, "sha256": sha.hexdigest(), "downloaded_at": now})
    changed = known and known["sha256"] != sha.hexdigest()
    status = "CHANGED" if changed else "ok     "
    return f"{status} {job['path']} ({size / 1e6:.1f} MB)"


def fetch_with_retries(job):
    # INEGI answers with an error page now and then when it is busy
    for wait in (5, 30, 120, 300, None):
        try:
            return fetch(job)
        except (requests.RequestException, OSError, zipfile.BadZipFile):
            if wait is None:
                raise
            time.sleep(wait)


def download(areas, workers=4):
    jobs = {j["path"]: j for area in areas for j in jobs_for(area)}
    failed = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fetch_with_retries, j): j for j in jobs.values()}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                print(f"[{i}/{len(jobs)}] {fut.result()}", flush=True)
            except Exception as e:
                failed.append(futures[fut]["path"])
                print(f"[{i}/{len(jobs)}] FAILED {futures[fut]['path']}: {e}", flush=True)
    return failed

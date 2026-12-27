"""Download the car network's photos: a random 1,000 from Songdo Vision, about 3 GB.

  uv run python -m carnet.prepare_data

Songdo Vision: Fonod et al. 2025, CC BY 4.0, https://doi.org/10.5281/zenodo.13828407.
Zenodo allows 133 requests a minute, so photos are fetched at about 100. Photos
already on disk are skipped, so an interrupted run can be started again.
"""

import random
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from handnet.remote_zip import Member, fetch, list_members

OUT = Path(__file__).resolve().parent.parent / "data" / "songdo"
ZIP = "https://zenodo.org/api/records/21728430/files/{split}.zip/content"
PHOTOS = {"train": 820, "test": 180}
SECONDS_APART = 0.6
HEADER = 400  # more than a zip member's local header, whose length is only known once read

_lock = threading.Lock()
_next = 0.0


def paced(url: str, start: int, end: int) -> bytes:
    global _next
    with _lock:
        at = max(_next, time.monotonic())
        _next = at + SECONDS_APART
    time.sleep(max(0.0, at - time.monotonic()))
    return fetch(url, start, end)


def unpack(data: bytes, at: int, member: Member) -> bytes:
    """The file whose local zip header starts at `at`."""
    if data[at : at + 4] != b"PK\x03\x04":
        raise ValueError(f"no zip header for {member.name}")
    name, extra = struct.unpack("<HH", data[at + 26 : at + 30])
    body = data[at + 30 + name + extra :][: member.compressed]
    if len(body) != member.compressed:
        raise ValueError(f"{member.name} was cut short")
    return body if member.method == 0 else zlib.decompress(body, -15)


def download(split: str, count: int) -> None:
    url, folder = ZIP.format(split=split), OUT / split
    folder.mkdir(parents=True, exist_ok=True)
    members = list_members(url, tail_bytes=8 << 20)
    images = {Path(m.name).stem: m for m in members if m.name.endswith(".jpg")}
    labels = {Path(m.name).stem: m for m in members if m.name.endswith(".txt")}
    names = sorted(images.keys() & labels.keys())
    random.Random(0).shuffle(names)
    names = names[:count]

    # The labels are small and sit together, so they come in one request.
    first = min(m.offset for m in labels.values())
    last = max(m.offset + m.compressed for m in labels.values()) + HEADER
    block = paced(url, first, last)
    for name in names:
        label = unpack(block, labels[name].offset - first, labels[name])
        (folder / f"{name}.txt").write_bytes(label)

    def photo(name: str) -> None:
        path, m = folder / f"{name}.jpg", images[name]
        if path.exists():
            return
        part = path.with_suffix(".part")
        part.write_bytes(unpack(paced(url, m.offset, m.offset + m.compressed + HEADER), 0, m))
        part.rename(path)

    with ThreadPoolExecutor(6) as pool:
        for done, _ in enumerate(pool.map(photo, names), 1):
            if done % 100 == 0:
                print(split, done, flush=True)


if __name__ == "__main__":
    for split, count in PHOTOS.items():
        download(split, count)

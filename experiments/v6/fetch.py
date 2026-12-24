"""Fixed checkpoints of the original GGUF for a second and third MLP."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from source import read_range

ranges = {31: 3222095200, 63: 5935323488}
size = 19496960
root = Path("testdata")


def fetch(task):
    block, n = task
    start = ranges[block] + n * size
    name = ("down", "gate", "up")[n]
    p = root / f"{block}-{name}.bin"
    if not p.exists():
        p.write_bytes(read_range(start, size))
    data = p.read_bytes()
    if len(data) != size:
        raise ValueError(p)
    digest = hashlib.sha256(data).hexdigest()
    print(p, digest, flush=True)
    return digest + "  " + str(p)


if __name__ == "__main__":
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        sums = list(pool.map(fetch, [(b, i) for b in ranges for i in range(3)]))
    path = Path("testdata.sha256")
    final = "\n".join(sums) + "\n"
    if path.exists() and path.read_text() != final:
        raise ValueError("Held-out tensor hash mismatch")
    path.write_text(final)

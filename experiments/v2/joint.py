"""Combine two FFN projections over the same post-Hadamard activation."""

import csv
import hashlib
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bonsai import NAME, decode, load, metadata, read_range
from flexible import flexible
from verify import pack

UP_SHA = "55a259b83bf474c84718865930ab57f43b6c678b808dd12eb42812583bb9f7af"
UP_NAME = "blk.0.ffn_up.weight"
UP_OFFSET = 624742752
ROOT = Path("v2")
M = 17408


def check_header(h):
    tensors = metadata(h)
    for name, start in [(NAME, 605245792), (UP_NAME, UP_OFFSET)]:
        if tensors[name] != ((M, 5120), 143, start):
            raise ValueError("Unexpected tensor type, shape or offset")

    def array(key, kind):
        token = ("prism.hadamard." + key).encode()
        p = h.index(token) + len(token)
        a, b, count = struct.unpack_from("<IIQ", h, p)
        if (a, b) != (9, kind):
            raise ValueError("Unknown metadata")
        return p + 16, count

    p, count = array("weight_names", 8)
    names = []
    for _ in range(count):
        size = struct.unpack_from("<Q", h, p)[0]
        names.append(h[p + 8 : p + 8 + size].decode())
        p += 8 + size
    if not {NAME, UP_NAME} <= set(names):
        raise ValueError("Expected both projections in the transformed set")
    widths, signs = [
        np.frombuffer(h, dtype="<i4", offset=p, count=m)
        for p, m in (array("sign_widths", 5), array("sign_values", 5))
    ]
    if (
        widths.tolist() != [5120, 6144, 17408]
        or widths.sum() != len(signs)
        or not np.isin(signs, [-1, 1]).all()
    ):
        raise ValueError("Unexpected signs")
    return hashlib.sha256(signs[:5120]).hexdigest()


def up():
    path = Path("up.bin")
    if not path.exists():
        check_header(read_range(0, 12 * 1024**2))
        raw = read_range(UP_OFFSET, M * 40 * 28)
        if hashlib.sha256(raw).hexdigest() != UP_SHA:
            raise ValueError("Bad download")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != UP_SHA:
        raise ValueError("Invalid up.bin")
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(M, 40, 28))


def verify(g, w, s, raw):
    restored = g.evaluate(np.eye(128, dtype=np.int16))
    np.testing.assert_array_equal(restored, w)
    np.testing.assert_array_equal(pack(restored, s), raw)


def stats(g):
    # Topological depth and liveness for this fixed traversal, with immediate output stores.
    depth = np.zeros(1 + g.n + g.size, dtype=np.int32)
    last = np.arange(len(depth), dtype=np.int32)
    pos = g.n + 1
    for layer in g.layers:
        ids = np.abs(layer)
        depth[pos : pos + len(layer)] = 1 + depth[ids].max(1)
        np.maximum.at(last, ids.ravel(), np.repeat(np.arange(pos, pos + len(layer)), 2))
        pos += len(layer)
    peak = np.cumsum(1 - np.bincount(last, minlength=len(depth))).max()
    return int(depth.max()), int(peak)


def trial(p):
    raw = np.vstack([load()[:, 0], up()[:, 0]])
    w, s = decode(raw)
    g, *_ = flexible(w, p)
    verify(g, w, s, raw)
    return dict(parts=p, ops=g.size)


def measure(task):
    i, p = task
    raw = np.vstack([load()[:, i], up()[:, i]])
    w, s = decode(raw)
    separate = []
    for left in [0, M]:
        sl = slice(left, left + M)
        g, *_ = flexible(w[sl], 16)
        verify(g, w[sl], s[sl], raw[sl])
        separate.append(g.size)
    joint, initial, pairs = flexible(w, p)
    verify(joint, w, s, raw)
    depth, peak = stats(joint)
    return dict(
        group=i,
        gate=separate[0],
        up=separate[1],
        parts=p,
        joint=joint.size,
        saved=sum(separate) - joint.size,
        initial=initial,
        pairs=pairs,
        depth=depth,
        live=peak,
    )


def save(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    load()
    up()
    with ProcessPoolExecutor(max_workers=3) as pool:
        trials = list(pool.map(trial, [14, 15, 16, 17, 18]))
        print(trials, flush=True)
        save("trials.csv", trials)
        p = min(trials, key=lambda t: t["ops"])["parts"]
        rows = list(pool.map(measure, [(i, p) for i in range(40)]))
    save("joint.csv", rows)
    print({k: sum(r[k] for r in rows) for k in ("gate", "up", "joint", "saved")})

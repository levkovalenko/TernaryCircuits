"""Lossless factorization W = S D, with shared D and per-matrix row selectors."""

import csv
import hashlib
from pathlib import Path

import numpy as np

from bonsai import SHA, decode, load, read_range

M = 17408
N = 2 * M
G = 40
K = 128
UP_SHA = "55a259b83bf474c84718865930ab57f43b6c678b808dd12eb42812583bb9f7af"
ROOT = Path("data")
RESULTS = Path("results")


def up():
    path = Path("up.bin")
    if not path.exists():
        block = read_range(624742752, M * G * 28)
        if hashlib.sha256(block).hexdigest() != UP_SHA:
            raise ValueError("Unexpected up tensor")
        path.write_bytes(block)
    if hashlib.sha256(path.read_bytes()).hexdigest() != UP_SHA:
        raise ValueError("Invalid up.bin")
    return np.memmap(path, dtype="u1", mode="r", shape=(M, G, 28))


def factor(w, k):
    n = len(w)
    parts = (K + k - 1) // k
    pad = k * parts - K
    # Zero coefficient padding. Biased trits, input #0 is the least significant digit.
    unsigned = np.pad(w, ((0, 0), (0, pad))).reshape(n, parts, k).astype("i4") + 1
    code = unsigned @ (3 ** np.arange(k, dtype="i4"))
    # Use a smaller last dictionary when the final block is incomplete.
    if pad:
        code[:, -1] -= (3**k - 3 ** (k - pad)) // 2
    return code.astype("u1" if k <= 5 else "<u2")


def expand(code, k):
    return (
        (((code.astype("i4")[:, :, None] // (3 ** np.arange(k, dtype="i4"))) % 3) - 1)
        .reshape(len(code), -1)[:, :K]
        .astype("i1")
    )


def q2(w):
    v = (w + 1).astype("u1").reshape(-1, 16, 32, 4).transpose(0, 2, 1, 3)
    out = v[:, 0::4] | (v[:, 1::4] << 2) | (v[:, 2::4] << 4) | (v[:, 3::4] << 6)
    for h in range(4):
        np.testing.assert_array_equal((out >> (2 * h)) & 3, v[:, h::4])
    return out


def lut3(code):
    c = code.astype("<u2")
    rows = c[:, :42].reshape(-1, 14, 3)
    v = rows[:, :, 0] | rows[:, :, 1] << 5 | rows[:, :, 2] << 10
    for bit in range(4):
        v[:, bit] |= ((c[:, 42] >> bit) & 1) << 15
    return v.reshape(-1, 32, 14).transpose(0, 2, 1)


def measure(code, k):
    widths = [min(k, K - i) for i in range(0, K, k)]
    active = sum(
        np.count_nonzero(code[:, i] != (3**d - 1) // 2) for i, d in enumerate(widths)
    )
    costs = sum((3**d - 1) // 2 - d for d in widths)
    return int(active), costs


def prepare():
    ROOT.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    gate, other = load(), up()
    writers = {
        key: (ROOT / key).open("wb")
        for key in ("ref", "scales", "q2", "lut3", "s4", "s5", "s5t", "s6", "s8")
    }
    records = []
    try:
        for i in range(G):
            w, s = decode(np.vstack([gate[:, i], other[:, i]]))
            w.tofile(writers["ref"])
            s.astype("<f2").tofile(writers["scales"])
            q2(w).tofile(writers["q2"])
            for k in (3, 4, 5, 6, 8):
                idx = factor(w, k)
                np.testing.assert_array_equal(expand(idx, k), w)
                used, dict_cost = measure(idx, k)
                # All rows of the two projections are nonzero.
                if not np.all(np.any(w, axis=1)):
                    raise ValueError("Unexpected empty row")
                records.append(
                    dict(
                        group=i,
                        width=k,
                        nonzeros=used,
                        build=dict_cost,
                        additions=used - len(w) + dict_cost,
                        fixed=idx.size - len(w) + dict_cost,
                    )
                )
                if k == 3:
                    lut3(idx).tofile(writers["lut3"])
                else:
                    idx.tofile(writers["s" + str(k)])
                if k == 5:
                    idx.reshape(-1, 32, 26).transpose(0, 2, 1).tofile(writers["s5t"])
    finally:
        for f in writers.values():
            f.close()
    with (RESULTS / "factors.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=records[0])
        out.writeheader()
        out.writerows(records)
    for k in (3, 4, 5, 6, 8):
        print(
            k,
            {
                key: sum(r[key] for r in records if r["width"] == k)
                for key in ("nonzeros", "build", "additions", "fixed")
            },
            flush=True,
        )
    print("Both matrices verified", SHA, UP_SHA)


if __name__ == "__main__":
    prepare()

"""Offline check: reconstruct the exact bytes of the upstream tensor from saved graphs."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from bonsai import SHA, decode
from tree import Graph


def read_graph(file):
    with np.load(file, allow_pickle=False) as data:
        ops = data["ops"]
        lengths = data["lengths"]
        if lengths.sum() != len(ops) or (lengths < 0).any():
            raise ValueError("Invalid layer boundaries")
        layers = np.split(ops, lengths.cumsum()[:-1])
        g = Graph(int(data["n"]), layers, data["outputs"])
        return g, data["scale"]


def pack(w, scales):
    """Inverse of PTQ1_0, computed independently with base-3 place values."""
    if not np.isin(w, [-1, 0, 1]).all():
        raise ValueError("Nonternary matrix")
    result = []
    for begin, width, digits in [(0, 16, 5), (80, 8, 5), (120, 2, 4)]:
        trits = (
            w[:, begin : begin + width * digits]
            .reshape(-1, digits, width)
            .astype(np.int32)
            + 1
        )
        val = np.einsum("ijk,j->ik", trits, 3 ** np.arange(4, 4 - digits, -1))
        result.append(((val * 256 + 242) // 243).astype(np.uint8))
    return np.column_stack(
        [*result, scales.astype("<f2").view(np.uint8).reshape(-1, 2)]
    )


def apply(x, directory=Path("results")):
    """Reference projection on a single already transformed integer input."""
    if x.shape != (5120,) or x.dtype != np.int8:
        raise ValueError("Expected int8 vector of length 5120")
    result = np.zeros(17408, dtype=np.float64)
    for i, chunk in enumerate(x.reshape(40, 128)):
        g, s = read_graph(directory / f"best{i:02}.npz")
        result += g.evaluate(chunk.astype(np.int32)) * s.astype(np.float64)
    return result


def verify(directory, restore):
    raw = np.empty((17408, 40, 28), dtype=np.uint8)
    x = np.random.default_rng(42).integers(-128, 128, size=5120, dtype=np.int8)
    expected = np.zeros(17408, dtype=np.float64)
    with (directory / "pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    for i in range(40):
        g, s = read_graph(directory / f"best{i:02}.npz")
        if g.size != int(rows[i]["additions"]):
            raise ValueError("DAG size mismatch")
        w = g.evaluate(np.eye(128, dtype=np.int32))
        raw[:, i] = pack(w, s)
        a, b = decode(raw[:, i])
        expected += (a.astype(np.int32) @ x[128 * i : 128 * (i + 1)]) * b.astype(
            np.float64
        )
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA:
        raise ValueError(f"Digest mismatch: {digest}")
    np.testing.assert_array_equal(apply(x, directory), expected)
    print("All 89,128,960 coefficients and scales verified. SHA256:", digest)
    if restore:
        with Path("gate.bin").open("xb") as file:
            file.write(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--restore", action="store_true", help="also create gate.bin from the DAGs"
    )
    args = parser.parse_args()
    verify(Path("results"), args.restore)

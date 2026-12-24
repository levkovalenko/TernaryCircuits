"""Read and validate the three GGUF slices. No model download."""

import hashlib
from pathlib import Path

import numpy as np


def decode(raw):
    out = []
    for start, width, digits in [(0, 16, 5), (16, 8, 5), (24, 2, 4)]:
        q = raw[:, start : start + width].astype(np.int32)
        out.extend((((q * 3**i) & 255) * 3 >> 8) - 1 for i in range(digits))
    return np.concatenate(out, axis=-1).astype(np.int8)


def tensors():
    shapes = {"gate": (17408, 40), "up": (17408, 40), "down": (5120, 136)}
    out = {}
    for line in Path("weights.sha256").read_text().splitlines():
        digest, name = line.split()
        with open(name, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Bad checksum {name}")
        key = Path(name).stem
        out[key] = np.memmap(name, mode="r", dtype="u1", shape=shapes[key] + (28,))
    return out


def group(t, g):
    return decode(np.vstack([t[n][:, g, :] for n in ("gate", "up")]))


def scales(raw):
    return raw[:, :, 26:].copy().view("<f2")[:, :, 0]

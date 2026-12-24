"""Recover the two exact original GGUF tensors from the distributed ELF without loading it."""

import hashlib
from pathlib import Path

import numpy as np

from bonsai import SHA
from prepare import UP_SHA, G, M, N, expand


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


def recover():
    elf = Path("libbonsai_gate_up.so").read_bytes()
    marker = bytes.fromhex(
        "d8b15bf1d69c34b04cb5b05f4df13f7b5e4ccfaab4a162ccb004ea79f1d9cb47795420bbec9ab6368b177fb1e034cb1d"
    )
    offset = elf.find(marker)
    if offset < 0:
        raise ValueError("Expected the embedded weights of the supplied build")
    sizes = (N * G * 26, N * G * 2)
    a = elf[offset : offset + sizes[0]]
    b = elf[offset + sizes[0] : offset + sum(sizes)]
    if (
        hashlib.sha256(a).hexdigest()
        != "e327ed8b19446c14c21a954d387fa43d2dee08ea6751505bc632356eeb83a600"
        or hashlib.sha256(b).hexdigest()
        != "443825b2e79c9e4e273bcc494201ffc93ca2f962c7331073e03d3cb1dbf2fd8f"
    ):
        raise ValueError("Invalid selector data")
    selectors = np.frombuffer(a, dtype="u1").reshape(G, N // 32, 26, 32)
    scales = np.frombuffer(b, dtype="<f2").reshape(G, N)
    raw = np.empty((N, G, 28), dtype="u1")
    for g in range(G):
        idx = selectors[g].transpose(0, 2, 1).reshape(N, 26)
        raw[:, g] = pack(expand(idx, 5), scales[g])
    for name, value, expected in [
        ("gate.bin", raw[:M], SHA),
        ("up.bin", raw[M:], UP_SHA),
    ]:
        digest = hashlib.sha256(value).hexdigest()
        if digest != expected:
            raise ValueError(name)
        path = Path(name)
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"{name} already contains different data")
        else:
            with path.open("xb") as fp:
                fp.write(value)
        print(name, digest)
    return raw


if __name__ == "__main__":
    recover()

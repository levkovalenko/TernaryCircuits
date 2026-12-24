"""Bindings for the embedded two-projection CPU kernel. Input is post-transform int8."""

import ctypes as ct
import platform
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=2)
def _load(fast):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The included library requires Linux x86-64-v4")
    flags = set(
        next(
            line
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("flags")
        ).split()
    )
    missing = {
        "avx512f",
        "avx512bw",
        "avx512cd",
        "avx512dq",
        "avx512vl",
        "avx2",
        "f16c",
        "fma",
    } - flags
    if missing:
        raise RuntimeError(f"Missing CPU features: {sorted(missing)}")
    dll = ct.CDLL(str(Path(__file__).with_name("libbonsai_gate_up.so").resolve()))
    fn = dll.bonsai_gate_up_fast if fast else dll.bonsai_gate_up
    fn.argtypes = [
        np.ctypeslib.ndpointer(np.int8, ndim=2, flags="C_CONTIGUOUS"),
        ct.c_int,
        np.ctypeslib.ndpointer(np.float32, ndim=2, flags="C_CONTIGUOUS"),
    ]
    fn.restype = ct.c_int
    return fn


def gate_up(x: np.ndarray, *, fast: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Two float32 matrices of shape [batch,17408], before SwiGLU."""
    if not isinstance(x, np.ndarray) or x.dtype != np.int8:
        raise TypeError("Input must be an int8 NumPy array")
    if x.shape not in ((1, 5120), (32, 5120)):
        raise ValueError("Expected (1,5120) or (32,5120)")
    if fast and x.shape[0] != 32:
        raise ValueError("fast=True requires batch 32")
    out = np.empty((x.shape[0], 34816), dtype=np.float32)
    status = _load(fast)(np.ascontiguousarray(x), x.shape[0], out)
    if status:
        raise RuntimeError(f"gate_up failed with status {status}")
    return out[:, :17408], out[:, 17408:]


if __name__ == "__main__":
    x = np.random.default_rng(42).integers(-128, 128, (32, 5120), dtype=np.int8)
    g, u = gate_up(x)
    a, b = gate_up(x[:1])
    np.testing.assert_array_equal(g[:1], a)
    np.testing.assert_array_equal(u[:1], b)
    print(g.shape, u.shape, "single and batched CPU kernels agree")

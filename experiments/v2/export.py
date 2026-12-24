"""Reorder AVX operands offline. No runtime conversion of the weight matrix."""

from pathlib import Path

import numpy as np

from bonsai import decode, load
from joint import M
from verify import read_graph


def write_layout(w, base, files):
    # Interleave 16 independent output rows per VNNI vector.
    unsigned = (w.astype(np.int16) + 1).astype("u1")
    # Kernel VNNI computes a block of four input coordinates per output lane.
    v = unsigned.reshape(M // 16, 16, 32, 4).transpose(0, 2, 1, 3)
    v.tofile(files["vnni"])
    packed = v[:, 0::4] | (v[:, 1::4] << 2) | (v[:, 2::4] << 4) | (v[:, 3::4] << 6)
    packed.tofile(files["q2"])
    # Balanced ternary code shifted into [0,6560].
    code = (unsigned.reshape(M, 16, 8) @ (3 ** np.arange(8))).astype("<u2")
    code.tofile(files["lut8"])
    # 42 triplets and 1 pair. Three indices in a 16-bit word.
    first = (unsigned[:, :126].reshape(M, 42, 3) @ np.array([1, 3, 9])).astype("<u2")
    index = first[:, 0::3] | first[:, 1::3] << 5 | first[:, 2::3] << 10
    tail = unsigned[:, 126].astype("<u2") + 3 * unsigned[:, 127].astype("<u2")
    for j in range(4):
        index[:, j] |= ((tail >> j) & 1) << 15
    index.reshape(M // 32, 32, 14).transpose(0, 2, 1).tofile(files["lut3"])
    graph, scales = read_graph(Path(f"results/best{base:02}.npz"))
    ops = np.vstack(graph.layers).astype("<i4")
    np.array([len(ops)], dtype="<i4").tofile(files["dag"])
    ops.tofile(files["dag"])
    graph.outputs.astype("<i4").tofile(files["dag"])
    scales.astype("<f4").tofile(files["scale"])


if __name__ == "__main__":
    path = Path("layout")
    path.mkdir(exist_ok=True)
    b = load()
    files = {
        name: (path / name).open("wb")
        for name in ["vnni", "q2", "lut3", "lut8", "scale", "dag", "ref"]
    }
    try:
        for i in range(40):
            w, s = decode(b[:, i])
            w.tofile(files["ref"])
            write_layout(w, i, files)
    finally:
        for f in files.values():
            f.close()

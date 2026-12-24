"""Lossless program archive for v15 lowered circuits. No weight file at decode."""
import struct
import numpy as np
import zstandard as zstd

HEADER = struct.Struct("<4sIII")


def columns(a):
    # Store byte planes separately so runs of small deltas share a prefix.
    return np.ascontiguousarray(a.T, dtype="<i4").view("u1").reshape(
        a.shape[1], len(a), 4).transpose(0, 2, 1).tobytes()


def unpack(buf, pos, m, n):
    raw = np.frombuffer(buf, dtype="u1", count=4*m*n, offset=pos)
    return raw.reshape(n, 4, m).transpose(0, 2, 1).copy().view("<i4").reshape(n, m).T


def rule(level):
    # One implicit loop per run of identical left-hand sides. For (a,b)
    # emit the left increment and, within each run, the signed right step.
    a, b = level.T
    assert (np.diff(a) >= 0).all()
    step = np.diff(a, prepend=np.int32(0))
    right = np.where(step, b, np.diff(b, prepend=np.int32(0)))
    return np.column_stack((step, right))


def expand(code):
    step, right = code.T
    start = np.maximum.accumulate(np.where(step, np.arange(len(step)), 0))
    prefix = np.cumsum(right, dtype="i8")
    b = prefix - (prefix-right)[start]
    return np.column_stack((step.cumsum(), b)).astype("i4")


def archive(layers, dest, mode, level=5):
    head = HEADER.pack(mode, len(layers), *dest.shape)
    sizes = np.asarray(list(map(len, layers)), dtype="<u4").tobytes()
    if mode == b"raw1":
        data = b"".join(a.astype("<i4", copy=False).tobytes() for a in [*layers, dest])
    elif mode in (b"col1", b"run1"):
        data = b"".join(columns(rule(a) if mode == b"run1" else a) for a in layers)
        # Separate routing holes from addresses. One bit per slot, in
        # column order. Store the magnitude and sign as a single number.
        x = dest.T.ravel()
        present = x != 0
        data += np.packbits(present).tobytes()
        live = x[present]
        data += columns((2*abs(live)+(live < 0))[:, None])
    else:
        raise ValueError(mode)
    return zstd.ZstdCompressor(level=level, write_checksum=True).compress(head+sizes+data)


def decode(blob):
    buf = zstd.ZstdDecompressor().decompress(blob)
    mode, count, m, n = HEADER.unpack_from(buf)
    sizes = np.frombuffer(buf, "<u4", count=count, offset=HEADER.size).tolist()
    pos = HEADER.size+4*count
    layers = []
    for size in sizes:
        if mode == b"raw1":
            a = np.frombuffer(buf, "<i4", 2*size, pos).reshape(size, 2)
        else:
            a = unpack(buf, pos, size, 2)
            if mode == b"run1":
                a = expand(a)
        layers.append(a)
        pos += 8*size
    if mode == b"raw1":
        return layers, np.frombuffer(buf, "<i4", offset=pos).reshape(m, n)
    if mode not in (b"col1", b"run1"):
        raise ValueError(mode)
    length = (m*n+7)//8
    mask = np.unpackbits(np.frombuffer(buf, "u1", length, pos), count=m*n).astype(bool)
    pos += length
    ids = unpack(buf, pos, int(mask.sum()), 1).ravel()
    assert pos+4*len(ids) == len(buf)
    dest = np.zeros(m*n, "i4")
    dest[mask] = (ids//2)*(1-2*(ids%2))
    return layers, dest.reshape(n, m).T


def measure(layers, dest):
    sizes = {}
    for mode in (b"raw1", b"col1", b"run1"):
        blob = archive(layers, dest, mode)
        restored, output = decode(blob)
        assert np.array_equal(output, dest)
        assert all(np.array_equal(a,b) for a,b in zip(layers, restored, strict=True))
        sizes[mode.decode()] = len(blob)
    sizes["plain"] = HEADER.size+4*len(layers)+dest.nbytes+sum(a.nbytes for a in layers)
    sizes["runs"] = sum(1+np.count_nonzero(np.diff(a[:,0])) for a in layers)
    return sizes

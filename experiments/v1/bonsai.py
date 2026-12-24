"""Read a pinned GGUF v3 PTQ1_0 tensor via HTTP ranges, without loading the model."""

import hashlib
import struct
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np

REV = "28a7093cc25bc151cc2b284c5570f12ce343fdcf"
URL = (
    f"https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/{REV}/"
    "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
)
NAME = "blk.0.ffn_gate.weight"


def read_range(start, length):
    end = start + length - 1
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=100) as response:
        if not response.headers.get("Content-Range", "").startswith(
            f"bytes {start}-{end}/"
        ):
            raise ValueError("Expected HTTP range response")
        raw = response.read(length)
        if len(raw) != length:
            raise EOFError("Short range")
        return raw


def metadata(data):
    stream = BytesIO(data)

    def number(fmt):
        return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]

    def string():
        return stream.read(number("Q")).decode()

    def skip(kind):
        if kind == 8:
            stream.seek(number("Q"), 1)
        elif kind == 9:
            subtype, size = number("I"), number("Q")
            for _ in range(size):
                skip(subtype)
        else:
            stream.seek((1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)[kind], 1)

    if stream.read(4) != b"GGUF" or number("I") != 3:
        raise ValueError("Expected GGUF v3")
    count, pairs = number("Q"), number("Q")
    alignment = 32
    for _ in range(pairs):
        key, kind = string(), number("I")
        if key == "general.alignment" and kind == 4:
            alignment = number("I")
        else:
            skip(kind)
    tensors = {}
    for _ in range(count):
        name = string()
        shape = tuple(number("Q") for _ in range(number("I")))[::-1]
        tensors[name] = (shape, number("I"), number("Q"))
    base = (stream.tell() + alignment - 1) // alignment * alignment
    return {
        name: (shape, kind, base + offset)
        for name, (shape, kind, offset) in tensors.items()
    }


SHA = "bebb8f2fbc155f5d84afa3d5167b5a575d7fb4853d390556a4eb9f576096fc42"


def load(path=Path("gate.bin")):
    if not path.exists():
        desc = metadata(read_range(0, 12 * 1024**2))[NAME]
        if desc != ((17408, 5120), 143, 605245792):
            raise ValueError(f"Unexpected tensor: {desc}")
        raw = read_range(desc[-1], 17408 * 40 * 28)
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("Invalid tensor digest")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Cached tensor does not match pinned revision")
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(17408, 40, 28))


def decode(blocks):
    """Integer trits and independent FP16 scales in GGML logical order."""
    out = []
    for start, width, digits in [(0, 16, 5), (16, 8, 5), (24, 2, 4)]:
        q = blocks[..., start : start + width].astype(np.int32)
        out.extend((((q * 3**i) & 255) * 3 >> 8) - 1 for i in range(digits))
    scales = blocks[..., 26:].copy().view("<f2")[..., 0]
    return np.concatenate(out, axis=-1).astype(np.int8), scales

"""Read a pinned GGUF v3 PTQ1_0 tensor via HTTP ranges, without loading the model."""

import urllib.request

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

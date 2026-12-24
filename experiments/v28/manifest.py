"""Resolve all v17 PTQ1_0 offsets against the pinned GGUF tensor directory."""
import csv
from pathlib import Path
import struct
import sys

model = Path(sys.argv[1])
with model.open("rb") as f:
    h = f.read(12 << 20)
if h[:8] != b'GGUF\x03\0\0\0' or model.stat().st_size != 5993834848:
    raise ValueError("unexpected GGUF")
rows = list(csv.DictReader(open("../v17/out/matrices.csv")))
assert len(rows) == len({r["name"] for r in rows}) == 401
offsets = []
for r in rows:
    name = r["name"].encode()
    key = struct.pack("<Q",len(name)) + name
    pos = h.rindex(key)
    nd, cols, m, kind, rel = struct.unpack_from("<IQQIQ",h,pos+len(key))
    assert (nd, cols, m, kind) == (2, 128*int(r["groups"]), int(r["rows"]), 143)
    if name == b"blk.0.ffn_gate.weight":
        base = 605245792 - rel  # verified absolute offset in v4/fetch.py
    offsets.append((rel,r))
end = base
for rel,r in sorted(offsets):
    assert base+rel >= end
    end = base+rel+int(r["rows"])*int(r["groups"])*28
    assert end <= model.stat().st_size
    print(r["name"], r["rows"], r["groups"], base+rel, r["nnz"])

"""Rebuild v3 reference files for screen and fp. Needs NumPy only."""
from pathlib import Path
import hashlib
import numpy as np

def decode(raw):
    out=[]
    for start,width,digits in [(0,16,5),(16,8,5),(24,2,4)]:
        q=raw[:,start:start+width].astype(np.int32)
        out.extend((((q*3**i)&255)*3>>8)-1 for i in range(digits))
    return np.concatenate(out,axis=-1).astype(np.int8)

def q2(w):
    v=(w+1).astype("u1").reshape(-1,16,32,4).transpose(0,2,1,3)
    return v[:,0::4]|(v[:,1::4]<<2)|(v[:,2::4]<<4)|(v[:,3::4]<<6)

root=Path("data")
root.mkdir(exist_ok=True)
gate,up=(np.memmap(f"{name}.bin",dtype="u1",mode="r",shape=(17408,40,28)) for name in ("gate","up"))
with (root/"ref").open("wb") as ref,(root/"scales").open("wb") as scales,(root/"q2").open("wb") as codes:
    for g in range(40):
        raw=np.vstack([gate[:,g],up[:,g]])
        w=decode(raw)
        w.tofile(ref)
        raw[:,26:].tofile(scales)
        q2(w).tofile(codes)
for name,digest in [
    ("ref","667aace8492efd4aeb6db29f5c2d0bf8b8839912ab6fc124add6351b4112be52"),
    ("q2","28747ea977bcdbb348b1964b9ed3ba614c01e84e098a32b1119f2618fd7a5475"),
    ("scales","443825b2e79c9e4e273bcc494201ffc93ca2f962c7331073e03d3cb1dbf2fd8f")]:
    with (root/name).open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError(f"Bad {name} conversion")

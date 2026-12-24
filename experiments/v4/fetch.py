"""Read only four pinned byte ranges. Existing offline copies are verified."""
import hashlib
from pathlib import Path
import struct
import urllib.request

REV="28a7093cc25bc151cc2b284c5570f12ce343fdcf"
URL=f"https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/{REV}/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
ranges=[
 ("header",0,12582912,"3609b342c1042c58dbccad8492be23f20788322438f4c6cbe33f674cef3e49ab"),
 ("gate",605245792,19496960,"bebb8f2fbc155f5d84afa3d5167b5a575d7fb4853d390556a4eb9f576096fc42"),
 ("up",624742752,19496960,"55a259b83bf474c84718865930ab57f43b6c678b808dd12eb42812583bb9f7af"),
 ("down",585748832,19496960,"8ef86f2906ba50f48305087b049f4395d7c4b39ef21a103d6d7408d393cee5f0"),
]
for name,start,size,digest in ranges:
    p=Path(name+".bin")
    if p.exists():
        buf=p.read_bytes()
    else:
        end=start+size-1
        with urllib.request.urlopen(urllib.request.Request(URL,headers={"Range":f"bytes={start}-{end}"}),timeout=120) as res:
            if not res.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
                raise ValueError(f"Bad range {name}")
            buf=res.read(size+1)
    if len(buf)!=size or hashlib.sha256(buf).hexdigest()!=digest:
        raise ValueError(f"Invalid digest {name}")
    if not p.exists(): p.write_bytes(buf)
header=Path("header.bin").read_bytes()
def field(name,fmt):
    key=b"prism.hadamard."+name.encode()
    return struct.unpack_from("<"+fmt,header,header.index(key)+len(key))
if field("block_size","II")!=(4,1024) or field("sign_widths","IIQ3i")!=(9,5,3,5120,6144,17408):
    raise ValueError("Unexpected Hadamard parameters")
values=field("sign_values","IIQ28672i")
if values[:3]!=(9,5,28672) or set(values[3:])!={-1,1}: raise ValueError("Invalid signs")
signs=values[3:5123]+values[-17408:]
Path("signs.bin").write_bytes(struct.pack("<22528f",*signs))

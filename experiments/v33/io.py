"""Compulsory word and cache-line reloads after building a table.

For each set of sibling projections union their actual address masks.
Assume arbitrary replacement, no recomputation and no copies outside
the counted fast store. Charge only the two useful bytes per lookup.
"""
from pathlib import Path
import csv
import sys

root=Path(__file__).resolve().parent
def family(name):
    if name=="output.weight":
        return name
    _,b,part,_=name.split(".")
    if part in ("ffn_up","ffn_gate"):
        return b+"-mlp"
    if part in ("attn_qkv","attn_gate","attn_q","attn_k","attn_v"):
        return b+"-attn"
    return name

def collect(rows):
    import numpy as np
    keys={}
    offset=0
    data=np.memmap(root.parent/"v28/cache/sets",mode="r",dtype="<u4").reshape(-1,16,104)
    for r in rows:
        n=int(r["groups"])
        keys.setdefault(family(r["name"]),[]).append(data[offset:offset+n])
        offset+=n
    assert offset==len(data) and len(keys)==257
    samples=[]
    for key,arrays in keys.items():
        union=np.bitwise_or.reduce(arrays,axis=0)
        # One column per int16 address, padded at the end of the last line.
        bits=np.unpackbits(union.view("u1"),axis=2,bitorder="little")
        assert not bits[:,:,3281:].any()
        n=len(union)
        req=np.zeros((n,1641*32),dtype="u1")
        req[:,:16*3281]=bits[:,:,:3281].reshape(n,-1)
        lines=req.reshape(n,1641,32).any(axis=2)
        counts=req.sum(axis=1)
        hits=np.count_nonzero(lines,axis=1)
        # Preserve joint histogram without repeating family names.
        samples.extend((int(w),int(l)) for w,l in zip(counts,hits))
    from collections import Counter
    with (root/"out/requests.csv").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["int16","lines64","groups"])
        for (w,l),multiplicity in sorted(Counter(samples).items()):
            writer.writerow([w,l,multiplicity])

def main():
    with (root.parent/"v28/out/census.csv").open() as f:
        rows=list(csv.DictReader(f))
    if "--collect" in sys.argv:
        collect(rows)
    with (root/"out/requests.csv").open() as f:
        req=list(csv.DictReader(f))
    expected={family(r["name"]):int(r["groups"]) for r in rows}
    assert len(expected)==257
    words=[int(r["int16"]) for r in req for _ in range(int(r["groups"]))]
    lines=[int(r["lines64"]) for r in req for _ in range(int(r["groups"]))]
    assert len(words)==len(lines)==sum(expected.values())==16936
    assert all(0<w<=3281*16 and w<=32*l and 0<l<=1641 for w,l in zip(words,lines))
    print("257 families,",len(lines),"generated tables per decode")
    print("useful int16 entries",sum(words),"distinct lines summed",sum(lines),
          "min",min(lines),"max",max(lines))
    print("packed weights and scales",sum(int(r["octets"]) for r in rows)*14//8,"bytes")
    print("V31 indexed int32 loads",sum(int(r["octets"]) for r in rows))
    for k in (8,16,32,48,64,96,128):
        words_lb=sum(max(0,2*w-1024*k) for w in words)
        lines_lb=sum(max(0,64*l-1024*k) for l in lines)
        print(f"{k:3} KiB compulsory reloaded bytes: ideal word={words_lb} 64-byte line={lines_lb}")
if __name__=="__main__":
    main()

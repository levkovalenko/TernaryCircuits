"""Regenerate all inputs, Q8 bytes, integer partials and FP32 bits in NumPy."""
import argparse
from hashlib import sha256
import lzma
import numpy as np
from plans import CACHE, OUT, read, write, unpack


def make_x(n, seed, pattern):
    def rng():
        v = seed
        for _ in range(n*128):
            v ^= (v << 13) & 0xffffffff
            v ^= v >> 17
            v ^= (v << 5) & 0xffffffff
            yield (v & 65535) - 32768
    x = np.fromiter(rng(),dtype=np.float32).reshape(n,4,32)
    if pattern==0:
        x.fill(0)
    elif pattern==1:
        x[...,::2],x[...,1::2] = -127,127
    elif pattern==2:
        x.fill(0)
        x[...,0] = 1
    else:
        x *= np.exp2(np.arange(4)*3-20).astype(np.float32).reshape(1,4,1)
    return x


def reference(w, scales, x):
    maximum = np.max(abs(x), axis=-1)
    step = (maximum/np.float32(127)).astype("<f2")
    inverse = np.divide(np.float32(127),maximum,where=maximum>0,out=np.zeros_like(maximum))
    q = np.rint(x*inverse[...,None]).astype("i1")
    pack = np.empty((*q.shape[:2],34),dtype=np.int8)
    pack[...,:2] = step[...,None].view("i1")
    pack[...,2:] = q
    parts = np.einsum("rhk,bhk->hrb",w,q,dtype=np.int32).astype("<i2")
    # int <= 4096 times binary16 is exact in binary32. All four additions
    # and the last product are rounded to binary32 in the reference order.
    terms = parts.transpose(2,1,0).astype("<f4")*step[:,None,:].astype("<f4")
    result = terms[...,0].copy()
    for h in (1,2,3):
        result += terms[...,h]
    result = result * scales.astype("<f4") + np.float32(0)
    return pack.tobytes(), parts.tobytes(), result.tobytes()


def verify(executable, collect):
    raw = lzma.decompress((OUT/"blocks.ptq.xz").read_bytes())
    cursor = 0
    checks = []
    observed = (CACHE/"certificate.bin").read_bytes() if executable else None
    pos = 0
    for i,rec in enumerate(read(OUT/"blocks.csv")):
        size = int(rec["consumers"])*32
        block = np.frombuffer(raw,dtype="u1",count=size*28,offset=cursor).reshape(size,28)
        cursor += size*28
        w = unpack(block).reshape(size,4,32)
        scales = block[:,26:].copy().view("<f2").reshape(size)
        for n in (1,32):
            inputs = [(12345+i*71+j*17+n,j) for j in range(7)]
            inputs += [(20260817+i*10007+n*127+j,3) for j in range(12)]
            for j,(seed,pattern) in enumerate(inputs):
                pieces = reference(w,scales,make_x(n,seed,pattern))
                if executable:
                    for part,data in enumerate(pieces):
                        assert observed[pos:pos+len(data)]==data,(i,n,j,part)
                        pos += len(data)
                checks.append(dict(id=i,n=n,case=j,seed=seed,sha256=sha256(b"".join(pieces)).hexdigest()))
    assert cursor==len(raw) and (not executable or pos==len(observed))
    if collect:
        assert executable
        write(OUT/"checks.csv",checks)
    assert read(OUT/"checks.csv")==[{k:str(v) for k,v in row.items()} for row in checks]
    assert len({r["seed"] for r in checks if r["case"]>=7})==16*2*12
    print(len(checks),"input records, Q8, signed partials, FP32 verified")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--collect",action="store_true")
    cli.add_argument("--executable",action="store_true")
    args = cli.parse_args()
    verify(args.executable,args.collect)

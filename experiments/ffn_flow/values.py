"""Check the C++ oracle against an independent FWHT + Q8 implementation."""
import argparse
import csv
from hashlib import sha256
import lzma
from pathlib import Path
import struct
import numpy as np
from account import D, F, H, OUT, read, write


def digest(buf):
    return sha256(buf).hexdigest()


def signs_from_model(model):
    with model.open("rb") as f:
        header=f.read(12<<20)
    assert digest(header)=="3609b342c1042c58dbccad8492be23f20788322438f4c6cbe33f674cef3e49ab"
    key=b"prism.hadamard.sign_values"
    values=struct.unpack_from("<IIQ28672i",header,header.index(key)+len(key))
    assert values[:3]==(9,5,28672) and set(values[3:])=={-1,1}
    return np.packbits(np.asarray(values[-F:])<0).tobytes()


def transform(z,sign):
    v=np.frombuffer(z,dtype="<f4").reshape(-1,len(sign))*sign
    assert np.isfinite(v).all()
    v*=np.float32(1/32)
    for j in range(10):
        pair=v.reshape(-1,2,1<<j)
        first=pair[:,0].copy()
        pair[:,0]=first+pair[:,1]
        pair[:,1]=first-pair[:,1]
    sub=v.reshape(-1,32)
    peak=np.max(abs(sub),axis=1)
    step=(peak/np.float32(127)).astype("<f2")
    scale=np.divide(np.float32(127),peak,out=np.zeros_like(peak),where=peak!=0)
    q=np.empty((len(peak),34),dtype=np.int8)
    q[:,:2]=step[:,None].view(np.int8)
    q[:,2:]=np.rint(sub*scale[:,None]).astype("i1")
    return v.tobytes(),q.tobytes()


def labels():
    with (OUT/"probe.flow").open() as f:
        result=[(int(l),int(n)) for kind,action,l,n,*rest in csv.reader(f)
                if (kind,action)==("FLOW","check") and rest==["3"]]
    expected=[(layer,n if layer!=63 else 1) for n in (128,104) for layer in (0,17,47,63)]
    assert result==expected+[(layer,1) for layer in range(64)]
    return result


def collect(model):
    bits=signs_from_model(model)
    sign=(1-2*np.unpackbits(np.frombuffer(bits,dtype="u1")).astype("<f4"))
    examples=bytearray(bits)
    checks=[]
    with open("cache/values.bin","rb") as f:
        for i,(layer,n) in enumerate(labels()):
            fields=[f.read(n*s) for s in (4*D,4*F,4*F,34*(F//32),4*D)]
            x,z,rot,q,y=fields
            assert len(y)==4*D*n and np.isfinite(np.frombuffer(y,dtype="<f4")).all()
            assert transform(z,sign)==(rot,q),(layer,n)
            row=dict(index=i,layer=layer,n=n,x=digest(x),swiglu=digest(z),
                     rotated=digest(rot),q8=digest(q),down=digest(y))
            # Archive only the first and last tile on the three measured layers.
            for k,start in (("first",0),("last",n*F-H)):
                if layer in (0,17,47):
                    examples.extend(z[4*start:4*(start+H)])
                    row[k]=digest(rot[4*start:4*(start+H)]+q[34*(start//32):34*((start+H)//32)])
                else:
                    row[k]=""
            checks.append(row)
        assert not f.read(1)
    write(OUT/"values.csv",checks)
    (OUT/"tiles.xz").write_bytes(lzma.compress(bytes(examples)))


def verify():
    cases=labels()
    raw=lzma.decompress((OUT/"tiles.xz").read_bytes())
    pos=F//8
    sign=1-2*np.unpackbits(np.frombuffer(raw[:pos],dtype="u1")).astype("<f4")
    checks=read(OUT/"values.csv")
    assert len(checks)==len(cases)
    for i,((layer,n),r) in enumerate(zip(cases,checks,strict=True)):
        assert (i,layer,n)==tuple(int(r[k]) for k in ("index","layer","n"))
        for key in ("x","swiglu","rotated","q8","down"):
            assert len(bytes.fromhex(r[key]))==32
        if layer in (0,17,47):
            for key,s in (("first",sign[:H]),("last",sign[-H:])):
                assert digest(b"".join(transform(raw[pos:pos+4*H],s)))==r[key]
                pos+=4*H
    assert pos==len(raw)
    print(len(checks),"layer calls,",3*len(checks),"comparisons, 18 archived FWHT/Q8 examples")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--collect",type=Path)
    args=cli.parse_args()
    if args.collect:
        collect(args.collect)
    verify()

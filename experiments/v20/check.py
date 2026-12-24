"""Validate shared-input metadata, unpacking and the integer Q8 subtotals."""
import csv
from audit import HERE, INVENTORY, plan
from geometry import tensor, decode
from verify import verify
import hashlib
import multiprocessing as mp
import struct
import numpy as np


def metadata():
    header=(HERE.parent/"v4"/"header.bin").read_bytes()
    assert hashlib.sha256(header).hexdigest()=="3609b342c1042c58dbccad8492be23f20788322438f4c6cbe33f674cef3e49ab"
    def start(name):
        key=b"prism.hadamard."+name.encode()
        return header.index(key)+len(key)
    assert struct.unpack_from("<II",header,start("block_size"))==(4,1024)
    assert struct.unpack_from("<IIQ3i",header,start("sign_widths"))==(9,5,3,5120,6144,17408)
    values=struct.unpack_from("<IIQ28672i",header,start("sign_values"))
    assert values[:3]==(9,5,28672) and set(values[3:])=={-1,1}
    i=start("weight_names")
    assert struct.unpack_from("<IIQ",header,i)==(9,8,401)
    i+=16
    names=[]
    for _ in range(401):
        n,=struct.unpack_from("<Q",header,i)
        names.append(header[i+8:i+8+n].decode())
        i+=8+n
    with INVENTORY.open() as f:
        assert sorted(names)==sorted(r["name"] for r in csv.DictReader(f))
    print("verified_header=True hadamard_names=401 sign_widths=5120,6144,17408")


def run(b):
    rng=np.random.default_rng(200+b)
    total=0
    for names in (("gate","up"),("down",)):
        raw=[tensor(b,k) for k in names]
        assert len({w.shape[1] for w in raw})==1
        for g in range(raw[0].shape[1]):
            w=np.vstack([decode(a[:,g]) for a in raw])
            x=rng.integers(-128,128,size=128,dtype="i2")
            for compact in (True,False):
                verify(w,x,plan(len(w),compact))
            total+=w.size
    assert total==267386880
    return f"block={b} weights_per_plan={total} dots_per_plan={total//32} both_exact=True"


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    metadata()
    with mp.Pool(3) as pool:
        for msg in pool.map(run,(0,31,63)):
            print(msg)

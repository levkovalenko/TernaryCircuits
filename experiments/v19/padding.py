"""Use zero-weight signs as don't-care bits to share corrections across rows."""
import csv
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v18"))
from geometry import decode, tensor
from boolean import planes32


def intervals(w):
    return ((w<0).sum(axis=-1,dtype="i2"), 32-(w>0).sum(axis=-1,dtype="i2"))


def shared16(lo,hi):
    # Consecutive rows, no permutation. A whole tile falls back if the
    # intersection is empty. Sentinel -1 denotes a dynamic correction.
    a=lo.reshape(-1,16).max(axis=1)
    b=hi.reshape(-1,16).min(axis=1)
    return np.where(a<=b,np.clip(16,a,b),-1)


def palette(lo,hi):
    # Minimum interval stabbing, independent of physical row order.
    largest=np.full(33,-1,dtype="i2")
    np.maximum.at(largest,hi,lo)
    points=[]
    for end,start in enumerate(largest):
        if start > (points[-1] if points else -1):
            points.append(end)
    return points


def compile_masks(w,lo,hi):
    c=shared16(lo,hi)
    target=np.repeat(c,16)
    need=np.where(target<0,0,target-lo)
    zeros=w==0
    extra=zeros & (np.cumsum(zeros,axis=1,dtype="i2")<=need[:,None])
    m=planes32(w!=0)
    n=planes32((w<0)|extra)
    assert np.array_equal(n&m,planes32(w<0))
    assert np.array_equal(np.bitwise_count(n),lo+need)
    return m,n,c


def execute(m,n,c,x):
    a=np.repeat(c,16).astype("i4")
    fallback=a<0
    a[fallback]=np.bitwise_count(n[fallback])
    bits=planes32(((x.view("u1")[None,:]>>np.arange(8)[:,None])&1))
    for j,b in enumerate(bits):
        z=np.bitwise_count((b&m)^n).astype("i4")
        a+=z*((1<<j) if j<7 else -128)
    return a


def directions(mask, negative, width):
    # A Boolean plane sum modulo offset and output sign. No hash collisions.
    total=0
    for start in range(0,32,width):
        active=(mask>>start)&((1<<width)-1)
        minus=(negative>>start)&active
        sign=np.minimum(minus,active^minus)
        key=(active.astype("u8")<<width)|sign
        total+=len(np.unique(key))
    return total


def experiment(b):
    rng=np.random.default_rng(190+b)
    records=[]
    for name in ("gate","up","down"):
        raw=tensor(b,name)
        counts=np.zeros(13,dtype="i8")
        for g in range(raw.shape[1]):
            w=decode(raw[:,g])
            for h in range(4):
                z=w[:,h*32:h*32+32]
                x=rng.integers(-128,128,size=32,dtype="i1")
                lo,hi=intervals(z)
                m,n,c=compile_masks(z,lo,hi)
                assert np.array_equal(execute(m,n,c,x),z@x.astype("i4"))
                points=palette(lo,hi)
                covered=np.zeros(len(z),bool)
                for k in points:
                    covered |= (lo<=k)&(k<=hi)
                assert covered.all()
                counts+=np.array([len(z),np.count_nonzero((lo<=16)&(hi>=16)),
                                  len(c),np.count_nonzero(c==16),np.count_nonzero(c>=0),
                                  len(np.unique(m)),len(np.unique(n&m)),len(points),
                                  int(len(points)==1),1,
                                  *(directions(m,n,d) for d in (32,16,8))])
        records.append([b,name,*counts])
    return records


if __name__=="__main__":
    import multiprocessing as mp
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with mp.Pool(3) as pool, (HERE/"out"/"masks.csv").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("block projection dots fixed16 tiles all16 shared unique_support unique_negative palette_sum single slices dir32 dir16 dir8".split())
        for batch in pool.map(experiment,[0,31,63]):
            writer.writerows(batch)

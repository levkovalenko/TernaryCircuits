"""One-pass mixed plan. Bit-packed tables, unpacked int16 arithmetic."""
from schedule import options
from geometry import decode, tensor
from verify import half_table, pack, unfold
from plans import entries
import numpy as np
import multiprocessing as mp

PARTS={4:(8,8,8,8),5:(6,7,6,7,6),6:(5,5,5,5,6,6)}


def table11(x,parts):
    tables=[]
    start=0
    for k in parts:
        tables.append(half_table(x[start:start+k]))
        start+=k
    t=np.concatenate(tables)
    assert start==32 and t.min()>=-1024 and t.max()<=1023
    shift=np.arange(11,dtype="i2")
    data=np.packbits(((t[:,None]>>shift)&1).astype("u1"),bitorder="little")
    assert data.nbytes==(11*entries(parts)+7)//8
    return data,t


def lookup(data,idx):
    # Extract signed 11-bit fields, including fields spanning three bytes.
    pos=idx*11
    byte,shift=divmod(pos,8)
    word=data[byte].astype("i4")
    for j in (1,2):
        word|=data[np.minimum(byte+j,len(data)-1)].astype("i4")<<(8*j)
    return (((word>>shift)&2047)^1024)-1024


def test_tables():
    rng=np.random.default_rng(21)
    for p in PARTS.values():
        for x in [np.full(32,v,"i2") for v in (-128,127,0)]+list(rng.integers(-128,128,(32,32),dtype="i2")):
            data,t=table11(x,p)
            assert np.array_equal(lookup(data,np.arange(len(t))),t)
    assert table11(np.full(32,-128,"i2"),PARTS[4])[1].min()==-1024
    x=np.array([-128]*7+[127],dtype="i2")
    assert half_table(x).max()==1023
    print("table11_roundtrip=True extrema=-1024,1023")


def run(b):
    rng=np.random.default_rng(210+b)
    count=0
    for names in (("gate","up"),("down",)):
        raw=[tensor(b,k) for k in names]
        m=sum(len(a) for a in raw)
        row=min(v for v in options(m,32768,11) if v[1]==0)
        s=row[4]
        for g in range(raw[0].shape[1]):
            w=np.vstack([decode(a[:,g]) for a in raw])
            x=rng.integers(-128,128,size=128,dtype="i2")
            tables=[table11(x[32*h:32*h+32],PARTS[j])[0] for h,j in enumerate(s)]
            assert sum(a.nbytes for a in tables)==row[3]
            # Use v18 to generate 52-bit index fields per Q8. Select the
            # matching field from each layout; these are offline temporaries.
            layouts={j:np.unpackbits(pack(w,PARTS[j]),axis=1,bitorder="little") for j in set(s)}
            mixed=np.packbits(np.column_stack([layouts[j][:,52*h:52*h+52] for h,j in enumerate(s)]),
                              axis=1,bitorder="little")
            assert mixed.shape==(m,26)
            bits=np.unpackbits(mixed,axis=1,bitorder="little")
            for h,j in enumerate(s):
                field=bits[:,52*h:52*h+52]
                # Reuse v18's decoder by padding the three unused fields.
                stream=unfold(np.packbits(np.pad(field,((0,0),(0,156))),axis=1,bitorder="little"),PARTS[j])
                acc=np.zeros(m,"i4")
                offset=0
                start=32*h
                for width in PARTS[j]:
                    t,k=next(stream)
                    assert k==width and np.array_equal(t,w[:,start:start+k]@(3**np.arange(k,dtype="i4")))
                    acc+=np.sign(t)*lookup(tables[h],offset+abs(t))
                    offset+=(3**k+1)//2
                    start+=k
                assert np.array_equal(acc,w[:,32*h:32*h+32]@x[32*h:32*h+32].astype("i4"))
                count+=m
    assert count==8355840
    return f"block={b} dots={count} mixed_exact=True"


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    test_tables()
    with mp.Pool(3) as pool:
        for msg in pool.map(run,(0,31,63)):
            print(msg)

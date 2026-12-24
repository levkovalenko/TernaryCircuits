"""Lossless reference interpreter. Its vectorized temporaries are not a cache benchmark."""
import numpy as np
from plans import plan, entries
from geometry import decode, tensor
from boolean import check


def fields(parts):
    if parts == (6,7,6,7,6):
        return ((6,7),(6,7),(6,))
    assert parts in ((8,)*4,(5,)*4+(6,)*2)
    return tuple((k,) for k in parts)


def pack(w,parts):
    assert w.dtype==np.int8 and w.shape[1]==128
    bits=[]
    offset=0
    for _ in range(4):
        for f in fields(parts):
            k=sum(f)
            size=(3**k-1).bit_length()
            code=(w[:,offset:offset+k]+1) @ (3**np.arange(k,dtype="i4"))
            offset+=k
            bits.append((code[:,None]>>np.arange(size,dtype="i4") & 1).astype("u1"))
    result=np.packbits(np.column_stack(bits),axis=1,bitorder="little")
    assert result.shape==(len(w),26) and offset==128
    return result


def unfold(data,parts):
    bits=np.unpackbits(data,axis=1,bitorder="little")
    offset=0
    for _ in range(4):
        for f in fields(parts):
            n=(3**sum(f)-1).bit_length()
            z=bits[:,offset:offset+n] @ (1<<np.arange(n,dtype="i4"))
            offset+=n
            for k in f:
                z,code=np.divmod(z,3**k)
                yield code-(3**k-1)//2, k
            assert not z.any()
    assert offset==208


def half_table(x):
    # Signed balanced ternary index, high digit is the last coordinate.
    table=np.zeros((3**len(x)+1)//2,"i2")
    n=0
    for a in x:
        c=2*n+1
        table[c]=a
        table[c+1:c+n+1]=a+table[1:n+1]
        table[c-n:c]=a-table[1:n+1][::-1]
        n=c+n
    return table


def verify(w,x,parts):
    data=pack(w,parts)
    y=np.zeros((len(w),4),"i4")
    offset=0
    for t,k in unfold(data,parts):
        # Recover every coefficient, not just the value on the test input.
        code=t+(3**k-1)//2
        trits=(code[:,None]//(3**np.arange(k,dtype="i4")))%3-1
        assert np.array_equal(trits,w[:,offset:offset+k])
        table=half_table(x[offset:offset+k])
        y[:,offset//32]+=np.sign(t)*table[abs(t)]
        offset+=k
    assert offset==128
    want=(w.astype("i4")*x).reshape(len(w),4,32).sum(2)
    assert np.array_equal(y,want)


def run(b):
    rng=np.random.default_rng(180+b)
    total=0
    for name in ("gate","up","down"):
        raw=tensor(b,name)
        for g in range(raw.shape[1]):
            w=decode(raw[:,g])
            x=rng.integers(-128,128,size=128,dtype="i2")
            check(w,x.astype("i1"))
            for compact in (True,False):
                verify(w,x,plan(len(w),compact))
            total+=w.size
    return f"block={b} weights_per_plan={total} groups_per_plan={total//128} q8_dots_per_plan={total//32} both_exact=True bitserial_exact=True"


if __name__=="__main__":
    import multiprocessing as mp
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with mp.Pool(3) as pool:
        for msg in pool.map(run,(0,31,63)):
            print(msg)

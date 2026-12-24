"""One masked popcount per activation bit plus a constant per 32 weights."""
import numpy as np


def planes32(bits):
    assert bits.shape[-1]==32
    return np.packbits(bits,axis=-1,bitorder="little").view("<u4")[...,0]


def bitserial(w,x):
    assert w.dtype==x.dtype==np.int8 and x.shape==(128,) and w.shape[1]==128
    w=w.reshape(-1,4,32)
    mask=planes32(w!=0)
    neg=planes32(w<0)
    u=x.view("u1").reshape(4,32)
    acc=np.bitwise_count(neg).astype("i4")
    for j in range(8):
        bits=planes32((u>>j)&1)
        pc=np.bitwise_count((bits^neg)&mask).astype("i4")
        acc+=pc*((1<<j) if j<7 else -128)
    return acc


def check(w,x):
    got=bitserial(w,x)
    want=(w.astype("i4")*x).reshape(-1,4,32).sum(2)
    assert np.array_equal(got,want)

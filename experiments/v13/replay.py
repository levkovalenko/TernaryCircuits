"""Reconstruct each complete real basis from the example using integer witnesses."""
import hashlib
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"v10"))
from export import materialize,select


def complete(parity):
    # Independent verifier. Use high pivots, unlike the low pivots in pack.cpp.
    pivots = {}
    for pair in parity:
        x = int(pair[0]) | (int(pair[1])<<64)
        while x:
            col = x.bit_length()-1
            if col not in pivots:
                pivots[col]=x
                break
            x ^= pivots[col]
        if not x:
            raise ValueError("Dependent basis mod 2")
    return [i+1 for i in range(128) if i not in pivots]


def main():
    with np.load(HERE.parent/"v10/out/example.npz") as graph:
        layers = np.split(graph["pairs"],np.cumsum(graph["lengths"])[:-1])
        sel = graph["selector"]
    labels = np.load(HERE/"out/labels.npy")
    x = np.column_stack((np.eye(128,dtype="i4"),
                         np.random.default_rng(42).integers(-128,128,(128,32),dtype="i4")))
    values = materialize(layers,x)
    parity = np.packbits(values[:,:128]&1,axis=1,bitorder="little").view("<u8")
    outputs = np.empty((len(sel),x.shape[1]),dtype="i4")
    assert len(labels)==len(sel) and labels.min()==0
    order = np.argsort(labels,kind="stable")
    groups = np.split(order,np.cumsum(np.bincount(labels))[:-1])
    terms = 0
    for rows in groups:
        assert len(rows)
        i,j = np.nonzero(sel[rows])
        a = sel[rows][i,j]
        refs = abs(a)
        padding = complete(parity[refs])
        basis = np.concatenate((refs,np.asarray(padding,dtype="i4")))
        assert len(basis)==128
        # Generate the signed selector matrix and execute only its nonzeros.
        local = np.zeros_like(sel[rows])
        local[i,j] = np.sign(a)*np.arange(1,len(a)+1)
        outputs[rows] = select(local,values[np.r_[0,basis]])
        terms += len(a)
    np.testing.assert_array_equal(outputs,select(sel,values))
    print("basis count",len(groups),"rows",len(outputs),"terms",terms,
          "basis inputs 128, int8 inputs 32, exact",
          hashlib.sha256(labels.tobytes()).hexdigest())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()

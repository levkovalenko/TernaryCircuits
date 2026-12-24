"""Execute the published sparse products and a copy-free lowering of each."""
from contextlib import chdir
import csv
import numpy as np
from product import read_product,audit,digest
from inputs import OUT,OLD,c


def lower(factors):
    # Compose pure routing rows into signed addresses, retaining only true adds.
    addr=np.arange(129,dtype="i4")
    start=129
    layers=[]
    for f in factors[:-1]:
        ids=addr[abs(f)]*np.sign(f)
        active=np.count_nonzero(ids,axis=1)==2
        layer=ids[active]
        remap=ids.sum(axis=1,dtype="i4")
        remap[active]=np.arange(start,start+len(layer))
        addr=np.r_[np.int32(0),remap]
        start+=len(layer)
        if len(layer):
            layers.append(layer)
    last=factors[-1]
    return layers,addr[abs(last)]*np.sign(last)


def execute(layers,target,inputs):
    z=np.zeros((129+sum(map(len,layers)),inputs.shape[1]),dtype="i4")
    z[1:129]=inputs
    i=129
    for layer in layers:
        a,b=layer.T
        assert np.all(abs(layer)<i)
        z[i:i+len(layer)]=np.sign(a)[:,None]*z[abs(a)]+np.sign(b)[:,None]*z[abs(b)]
        i+=len(layer)
    out=np.zeros((len(target),inputs.shape[1]),dtype="i4")
    for a in target.T:
        out+=np.sign(a)[:,None]*z[abs(a)]
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with chdir(OLD):
        w=c.decode(c.base.tensors()["down"][:,0,:])
    x=np.column_stack((np.eye(128,dtype="i4"),
                       np.random.default_rng(42).integers(-128,128,(128,32),dtype="i4")))
    with (OUT/"product-block0.csv").open() as f:
        rows={int(r["height"]):r for r in csv.DictReader(f) if r["kind"]=="down" and r["group"]=="0"}
    for h in (7,8):
        fs=read_product(OUT/f"down-h{h}.npz")
        assert digest(fs)==rows[h]["sha256"]
        y,cost,depth,over=audit(fs,x)
        assert [cost,depth,over]==[int(rows[h][k]) for k in ("ops","depth","over7")]
        np.testing.assert_array_equal(y,w@x)
        layers,last=lower(fs)
        np.testing.assert_array_equal(y,execute(layers,last,x))
        refs=2*sum(map(len,layers))+np.count_nonzero(last)
        print(f"down 0/0 depth={depth} ops={cost} nnz={rows[h]['nnz']} direct_refs={refs} "
              f"rows={len(w)} basis=128 int8=32 exact=True")

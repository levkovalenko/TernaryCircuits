"""Certified sparsity limits for a single basis with bounded integral coordinates."""
from contextlib import chdir
import csv
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
V9 = HERE.parents[1] / "experiments/v9"
sys.path.insert(0,str(V9))
import certificate as v9
from check import records

CAPS = (2,3,4,5,6)


def support_bounds(m,g,overlap):
    """Assume Wq integral implies q integral, and 3G - mI positive definite."""
    n = len(g)
    i,j = np.triu_indices(n,1)
    # Exact support of the sparser of column i +/- column j.
    pair = int(np.min(g[i,i]+g[j,j]-(3*overlap[i,j]+np.abs(g[i,j]))//2))
    off = np.abs(g)
    np.fill_diagonal(off,0)
    # Width t selects at most t-1 off-diagonal entries in each Gram row.
    prefix = np.cumsum(np.sort(off,axis=1)[:,::-1],axis=1)
    result = []
    for k in CAPS:
        candidates = [int(g.diagonal().min()),pair]
        # r = squared norm. For r >= 3k the global energy bound alone suffices.
        for r in range(3,3*k):
            local = int(np.min(g.diagonal()-prefix[:,min(r,n)-2]))
            energy = max(m*r//3+1,local*r)
            height = min(k,r)
            candidates.append((energy+height**2-1)//height**2)
        candidates.append(m//k+1)
        result.append(min(candidates))
    return result


def generate():
    with chdir(v9.OLD):
        weights = {0:v9.tensors(),**v9.load_all()}
    for row in records():
        block,kind,g = int(row["block"]),row["kind"],int(row["group"])
        w = v9.decode(weights[block][kind][:,g,:])
        assert len(w)==int(row["rows"]) and np.isin(w,[-1,0,1]).all()
        assert int(row["gcd"])==1 and int(row["margin"])>0
        gram = v9.gram(w)
        yield block,kind,g,len(w),*support_bounds(len(w),gram,v9.gram(abs(w)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    from check import audit
    audit()
    with (HERE/"bounds.csv").open("w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["block","kind","group","m",*(f"k{k}" for k in CAPS)])
        writer.writerows(generate())

"""Use only equivalent variants. Verify the selected DAGs on the original inputs."""
import argparse
import csv
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import numpy as np
import controls as c

OUT = Path(__file__).resolve().parent / "out"
FIELDS = "block kind group control seed v10 ops saved depth graph_sha256 permutation".split()


def choose(name):
    with (OUT.parent.parent / "v10/out" / name).open() as f:
        baseline = {(int(r["block"]),r["kind"],int(r["group"])): int(r["ops"])
                    for r in csv.DictReader(f) if r["level"]=="2"}
    best = baseline.copy()
    choices = {}
    with (OUT / name).open() as f:
        for r in csv.DictReader(f):
            if r["control"] not in ("real","columns"):
                continue
            key = int(r["block"]),r["kind"],int(r["group"])
            if int(r["ops"])<best[key]:
                best[key] = int(r["ops"])
                choices[key] = r
    return baseline,choices


def rewire(dag,perm):
    """Replace references to inputs 1..128 in-place, preserving signs and node IDs."""
    np.testing.assert_array_equal(np.sort(perm),np.arange(128))
    for arr in [*dag.layers, dag.out, dag.selector]:
        idx = (arr!=0)&(np.abs(arr)<=128)
        refs = arr[idx]
        arr[idx] = np.sign(refs)*(1+perm[np.abs(refs)-1])


def verify(key):
    b,k,g = key
    r = choices[key]
    w = c.group(weights[b],g) if k=="pair" else c.decode(weights[b]["down"][:,g,:])
    # Permuting a row of indices reproduces the exact column mapping.
    variant,seed = r["control"],int(r["seed"])
    perm = c.transform(np.arange(128)[None,:],variant,seed,b,k,g)[0]
    x = np.ascontiguousarray(w[:,perm])
    dag,metrics = c.synthesize(x,k)
    assert list(map(str,metrics))==[r[t] for t in c.FIELDS[5:]]
    rewire(dag,perm)
    depth = c.base.certify(dag,w)
    h = hashlib.sha256()
    for a in [*dag.layers,dag.out]:
        h.update(np.asarray([a.size],dtype="<i4").tobytes())
        h.update(a.astype("<i4").tobytes())
    ops = dag.next-129
    return (*key,variant,seed,baseline[key],ops,baseline[key]-ops,depth,
            h.hexdigest()," ".join(map(str,perm)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--holdout",action="store_true")
    cli.add_argument("--jobs",type=int,default=3)
    args = cli.parse_args()
    os.chdir(c.base.OLD)
    name = "holdout.csv" if args.holdout else "block0.csv"
    baseline,choices = choose(name)
    weights = c.base.load_all() if args.holdout else {0:c.base.tensors()}
    path = OUT / ("relabel-"+name)
    with mp.get_context("fork").Pool(args.jobs) as pool, path.with_suffix(".tmp").open("w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(pool.imap(verify,sorted(choices)))
    path.with_suffix(".tmp").replace(path)

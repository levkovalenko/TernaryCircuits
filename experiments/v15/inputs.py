"""Rebuild the eight v12 substitutions. Other groups use the verified v11 cache."""
import csv
from contextlib import chdir
import hashlib
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
OLD=EXP/"v6"
CACHE=HERE/"cache"
OUT=HERE/"out"
sys.path.insert(0,str(EXP/"v12"))
import relabel
import controls as c


def refs(holdout):
    name="holdout.csv" if holdout else "block0.csv"
    baseline,choices=relabel.choose(name)
    with (EXP/"v12/out"/("relabel-"+name)).open() as f:
        replaced={(int(r["block"]),r["kind"],int(r["group"])):r for r in csv.DictReader(f)}
    assert choices.keys()==replaced.keys()
    return baseline,replaced


def path(key,sub=False):
    b,k,g=key
    return (CACHE if sub else EXP/"v11/cache")/f"{b}-{k}-{g:03d}.npz"


def matrix(raw,key):
    b,k,g=key
    return c.group(raw[b],g) if k=="pair" else c.decode(raw[b]["down"][:,g,:])


def rebuild(item):
    key,record=item
    _,k,_=key
    w=matrix(raw,key)
    perm=np.array(list(map(int,record["permutation"].split())))
    dag,_=c.synthesize(np.ascontiguousarray(w[:,perm]),k)
    relabel.rewire(dag,perm)
    assert c.base.certify(dag,w)==7 and dag.next-129==int(record["ops"])
    h=hashlib.sha256()
    for a in [*dag.layers,dag.out]:
        h.update(np.asarray([a.size],dtype="<i4").tobytes())
        h.update(a.astype("<i4").tobytes())
    assert h.hexdigest()==record["graph_sha256"]
    layers=dag.layers[:dag.dictionary_layers]
    np.savez(path(key,True),pairs=np.concatenate(layers),lengths=np.array(list(map(len,layers))),
             selector=dag.selector,perm=perm)
    return key


if __name__=="__main__":
    import argparse
    import multiprocessing as mp
    cli=argparse.ArgumentParser()
    cli.add_argument("--holdout",action="store_true")
    cli.add_argument("--jobs",type=int,default=3)
    args=cli.parse_args()
    CACHE.mkdir(exist_ok=True)
    with chdir(OLD):
        raw=c.base.load_all() if args.holdout else {0:c.base.tensors()}
    _,choices=refs(args.holdout)
    with mp.get_context("fork").Pool(args.jobs) as pool:
        print(pool.map(rebuild,choices.items()))

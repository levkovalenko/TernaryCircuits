"""Build or execute one group as W = AB using only integer additions and signs."""
import argparse
from contextlib import chdir
import csv
import hashlib
from pathlib import Path

import numpy as np


def materialize(layers, inputs):
    """B @ inputs. Slots 1..128 are inputs. Later slots are binary sums."""
    if inputs.ndim != 2 or inputs.shape[0] != 128 or inputs.dtype not in (np.int16,np.int32,np.int64):
        raise ValueError("Expected 128 by batch, signed 16/32/64-bit integers")
    if np.max(inputs) > np.iinfo(inputs.dtype).max // 128 or np.min(inputs) < -(np.iinfo(inputs.dtype).max // 128):
        raise ValueError("Use a wider dtype to avoid overflow")
    values = np.zeros((129 + sum(map(len,layers)),inputs.shape[1]),dtype=inputs.dtype)
    values[1:129] = inputs
    offset = 129
    for layer in layers:
        a,b = layer.T
        if layer.size and (np.abs(layer).max() >= offset or (layer==0).any()):
            raise ValueError("Invalid reference")
        values[offset:offset+len(layer)] = (
            values[abs(a)]*np.sign(a).astype(inputs.dtype)[:,None] +
            values[abs(b)]*np.sign(b).astype(inputs.dtype)[:,None])
        offset += len(layer)
    return values


def select(refs, values):
    """A @ values. Each row lists signed references with zero padding."""
    out = np.zeros((len(refs),values.shape[1]),dtype=values.dtype)
    for col in refs.T:
        out += values[abs(col)] * np.sign(col).astype(values.dtype)[:,None]
    return out


def evaluate(file, inputs):
    with np.load(file,allow_pickle=False) as data:
        layers = np.split(data["pairs"],np.cumsum(data["lengths"])[:-1])
        return select(data["selector"], materialize(layers, inputs))


def export(kind,group,file):
    from search_dictionary import OLD, base_plan, table, tensors, propose, construct, certify
    with chdir(OLD):
        w,p,state = base_plan(tensors(),(0,kind,group),table(False))
    plan = propose(w,p,state)
    dag,_,_ = construct(state,plan)
    certify(dag,w)
    with (Path(__file__).parent / "out" / "block0.csv").open() as f:
        ref = next(r for r in csv.DictReader(f) if r["kind"]==kind
                   and int(r["group"])==group and int(r["level"])==2)
    assert hashlib.sha256(plan.astype("<i4").tobytes()).hexdigest() == ref["plan_sha256"]
    layers = dag.layers[:dag.dictionary_layers]
    a = dag.selector
    pairs = np.concatenate(layers)
    terms = np.count_nonzero(a)
    assert len(pairs) + terms - len(w) == dag.next-129 == int(ref["ops"])
    ids = np.sort(abs(a),axis=1)
    assert not np.any((ids[:,1:]==ids[:,:-1]) & (ids[:,1:]!=0))
    eye = np.eye(128,dtype="i2")
    b = materialize(layers,eye)
    assert np.abs(b).max()<=2
    np.testing.assert_array_equal(select(a,b), w)
    with file.open("wb") as stream:
        np.savez_compressed(stream, kind=kind, block=0, group=group, pairs=pairs,
                            lengths=np.array(list(map(len,layers)),dtype="i4"),
                            selector=a, ops=dag.next-129, depth=7)
    np.testing.assert_array_equal(evaluate(file,eye),w)
    x = np.random.default_rng(42).integers(-128,128,(128,32),dtype="i4")
    np.testing.assert_array_equal(evaluate(file,x),w.astype("i4")@x)
    print(f"Block 0 {kind} group {group}")
    print(f"W {len(w)}x128, A {len(w)}x{len(b)-1}, B {len(b)-1}x128")
    print(f"B additions {len(pairs)}, A additions {terms-len(w)}, total {dag.next-129}")
    print(f"B max absolute coefficient {np.abs(b).max()}, file bytes {file.stat().st_size}")
    print("All 128 basis directions and 32 signed INT8 inputs verified")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the checks")
    parser=argparse.ArgumentParser()
    parser.add_argument("--kind",choices=["pair","down"],default="pair")
    parser.add_argument("--group",type=int,default=0)
    parser.add_argument("--file",type=Path,default=Path("out/example.npz"))
    args=parser.parse_args()
    export(args.kind,args.group,args.file)

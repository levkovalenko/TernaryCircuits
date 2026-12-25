"""Price a common signed basis, its exact residual and the remaining private DAGs."""
from hashlib import sha256
from pathlib import Path
import argparse
import lzma
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from v25.report import read, write
from v54.hypergraph import synthesize, solve
from v53.sample import generate

SAMPLE = HERE.parent / "v53/out/sample.csv"
PANEL = HERE / "out/pairs.i8.xz"


def collect(model):
    # Reuse V53 and reject any change to the actual sampled panels.
    (HERE / "cache").mkdir(exist_ok=True)
    generate(str(model))
    assert (HERE / "cache/sample.csv").read_bytes() == SAMPLE.read_bytes()
    panels = np.load(HERE / "cache/panels.npy")
    ids = [int(r["id"]) for r in read(SAMPLE) if r["right"]]
    PANEL.write_bytes(lzma.compress(panels[ids].tobytes()))


def ancestors(nodes, outputs):
    stack = list(map(abs,outputs))
    used = set()
    while stack:
        wire = stack.pop()
        if wire <= 32 or wire in used:
            continue
        used.add(wire)
        stack.extend(map(abs,nodes[wire-33]))
    return used


def factor(panel):
    dag, outputs = synthesize(panel,64)
    size = dag.check(panel,outputs)
    # Track supports of all local and common wires. Disjoint paths imply
    # a magnitude bound of 32*128 for the signed int8 dot products.
    supports = [0] + [1<<i for i in range(32)]
    for a,b in dag.nodes:
        u,v = supports[abs(a)],supports[abs(b)]
        assert not u & v
        supports.append(u | v)
    left, right = (ancestors(dag.nodes,outputs[j::2]) for j in (0,1))
    common = left & right
    assert len(left | right) == size
    # Each common wire depends only on other common wires and original coordinates.
    ordered = sorted(common)
    ids = {w:i for i,w in enumerate(ordered)}
    basis = np.zeros((len(common),32),dtype=np.int32)
    eye = np.eye(32,dtype=np.int32)

    def form(wire):
        row = eye[abs(wire)-1] if abs(wire)<=32 else basis[ids[abs(wire)]]
        return row if wire>0 else -row

    for j,w in enumerate(ordered):
        a,b = dag.nodes[w-33]
        assert max(abs(a),abs(b)) < w
        basis[j] = form(a) + form(b)
    # Expand only private wires. The cut gives W = A B + R, where R acts on x.
    mix = np.zeros((len(panel),len(common)),dtype=np.int32)
    residual = np.zeros_like(panel,dtype=np.int32)
    for i,root in enumerate(outputs):
        stack = [root]
        while stack:
            w = stack.pop()
            v = abs(w)
            sign = 1 if w>0 else -1
            if not v:
                continue
            if v<=32:
                residual[i,v-1] += sign
            elif v in common:
                mix[i,ids[v]] += sign
            else:
                stack.extend(sign*u for u in dag.nodes[v-33])
    assert np.array_equal(mix @ basis + residual,panel)
    assert all(np.max(np.abs(x),initial=0)<=1 for x in (mix,basis,residual))
    # A row's partial sums use disjoint signed coordinates. Check that property.
    assert np.array_equal(abs(mix) @ abs(basis) + abs(residual), abs(panel))
    terms = np.count_nonzero(mix,axis=1)+np.count_nonzero(residual,axis=1)
    flat = len(common) + int(np.maximum(0, terms-1).sum())
    return dict(shared=len(common), left=len(left-common), right=len(right-common),
                duplicate=len(left)+len(right), dag=size, flat=flat,
                mix=int(np.count_nonzero(mix)), residual=int(np.count_nonzero(residual)))


def analyze():
    selected = [r for r in read(SAMPLE) if r["right"]]
    panels = np.frombuffer(lzma.decompress(PANEL.read_bytes()),dtype=np.int8).reshape(-1,64,32)
    assert len(selected)==len(panels)==80
    costs = read(HERE.parent / "v54/out/costs.csv")
    pairs = []
    for r, w in zip(selected,panels,strict=True):
        assert sha256(w.tobytes()).hexdigest() == r["sha256"]
        old = costs[int(r["id"])]
        assert old["id"]==r["id"]
        result = factor(w)
        assert result["dag"] == int(old["64"])
        assert result["dag"] == result["shared"]+result["left"]+result["right"]
        assert result["duplicate"]-result["dag"] == result["shared"]
        separate = sum(solve(w[i::2],32) for i in (0,1))
        # One possible fixed-width program, including signed input and output references.
        bits = 1+(32+result["dag"]).bit_length()
        program = ((2*result["dag"]+64)*bits+7)//8
        pairs.append(dict(id=r["id"],family="FFN" if ".ffn_" in r["left"] else "KV",
                          direct=int(old["direct"]),independent=separate,**result,
                          bits=bits,program_bytes=program))
    return pairs


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--model",type=Path)
    model = cli.parse_args().model
    if model:
        collect(model)
    pairs = analyze()
    path = HERE / "out/costs.csv"
    if model:
        write(path,pairs)
    assert read(path)==[{k:str(v) for k,v in row.items()} for row in pairs]
    for family in ("FFN","KV","all"):
        subset = [r for r in pairs if r["family"]==family or family=="all"]
        print(family,len(subset),"pairs, shared wins",sum(r["dag"]<r["independent"] for r in subset))
        print({k:sum(r[k] for r in subset) for k in list(pairs[0])[2:] if k!="bits"})
        print("common wires",min(r["shared"] for r in subset),max(r["shared"] for r in subset))

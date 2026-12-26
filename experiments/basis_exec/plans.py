"""Freeze disjoint real 128-column blocks, emit and certify signed programs."""
import argparse
from collections import Counter
from hashlib import sha256
import lzma
from pathlib import Path
import random
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from v25.report import read, write
from v53.sample import unpack
from v54.hypergraph import synthesize
from v87.shared import ancestors

# Fixed before reading weights. The first layer of each family is a smoke case.
CASES = {
    "ffn": (("ffn_gate","ffn_up"), (0,14,31,63)),
    "qkv_gate": (("attn_qkv","attn_gate"), (0,14,29,62)),
    "q_k_v": (("attn_q","attn_k","attn_v"), (3,15,31,63)),
    "kv": (("attn_k","attn_v"), (3,15,31,63)),
}
OUT = HERE/"out"
CACHE = HERE/"cache"
ROWS = 32


def selection():
    occupied = set()
    for rec in read(HERE.parent/"v53/out/sample.csv"):
        n = ROWS if rec["right"] else 2*ROWS
        for key in ("left","right"):
            for i in range(0,n,ROWS):
                occupied.add((rec[key],int(rec["first_row"])+i,int(rec["group128"])))
    sizes = {r["name"]:(int(r["rows"]),int(r["groups"]))
             for r in read(HERE.parent/"v17/out/matrices.csv")}
    rng = random.Random(8708)
    for family,(kinds,layers) in CASES.items():
        for j,layer in enumerate(layers):
            names = [f"blk.{layer}.{kind}.weight" for kind in kinds]
            assert {sizes[name][1] for name in names} == {40}
            while True:
                g = rng.randrange(40)
                r = rng.randrange(min(sizes[name][0] for name in names)//ROWS)*ROWS
                keys = {(name,r,g) for name in names}
                if keys.isdisjoint(occupied):
                    occupied.update(keys)
                    break
            yield dict(family=family,layer=layer,split="test" if j else "smoke",
                       first_row=r,group128=g,consumers=len(names)),names


def sample(model):
    meta = subprocess.check_output([sys.executable,"../v28/manifest.py",model],text=True)
    layout = {key:tuple(map(int,rest)) for key,*rest in map(str.split,meta.splitlines())}
    result = bytearray()
    with model.open("rb") as f:
        for record,names in selection():
            for name in names:
                _,ng,offset,_ = layout[name]
                for i in range(record["first_row"],record["first_row"]+ROWS):
                    f.seek(offset+(i*ng+record["group128"])*28)
                    result.extend(f.read(28))
    return bytes(result)


def circuit(panel, consumers):
    # First emit every wire used by >=2 consumers. Preserve dependency order.
    dag, roots = synthesize(panel,len(panel))
    n = dag.check(panel,roots)
    uses = Counter(w for i in range(consumers)
                   for w in ancestors(dag.nodes,roots[i*ROWS:(i+1)*ROWS]))
    assert len(uses)==n and n < 32735
    common = {w for w in uses if uses[w]>=2}
    order = sorted(common)+sorted(set(uses)-common)
    renumber = dict(zip(order,range(33,n+33)))

    def ref(w):
        return (1 if w>=0 else -1)*renumber.get(abs(w),abs(w))

    nodes = [(ref(a),ref(b)) for w in order for a,b in [dag.nodes[w-33]]]
    roots = list(map(ref,roots))
    # Independently expand the emitted order. For shared programs split
    # rows into exact coordinates of the cut B and the input residual R.
    basis = np.zeros((33+n,32),dtype=np.int32)
    basis[1:33] = np.eye(32,dtype=np.int32)

    def form(w):
        return basis[w] if w>=0 else -basis[-w]

    cut = 32 + len(common)
    for i,(a,b) in enumerate(nodes,33):
        assert max(abs(a),abs(b)) < i
        assert not np.any(form(a)*form(b))
        basis[i] = form(a) + form(b)
    assert np.array_equal([form(w) for w in roots],panel)
    residual = mix = 0
    for target,root in zip(panel,roots,strict=True):
        stack = [root]
        reconstructed = np.zeros(32,dtype=np.int32)
        while stack:
            w = stack.pop()
            if abs(w)>cut:
                stack.extend(x if w>0 else -x for x in nodes[abs(w)-33])
            elif w:
                reconstructed += form(w)
                if abs(w)<=32:
                    residual += 1
                else:
                    mix += 1
        assert np.array_equal(reconstructed,target)
    payload = np.asarray([n,*[v for pair in nodes for v in pair],*roots],dtype="<i2").tobytes()
    return payload, (n,len(common),mix,residual)


def programs(raw):
    stats = []
    data = bytearray()
    cursor = 0
    for i,(meta,_) in enumerate(selection()):
        m = meta["consumers"]
        rows = m*ROWS
        block = raw[cursor:cursor+rows*28]
        cursor += rows*28
        packed = np.frombuffer(block,dtype=np.uint8).reshape(rows,28)
        w = unpack(packed)
        scales = packed[:,26:].copy().view("<f2")
        assert np.isfinite(scales).all()
        data.extend(bytes([m])+w.tobytes()+scales.tobytes())
        # Fixed dictionary of eight signed balanced-ternary quartets per subgroup.
        groups = w.reshape(rows,4,8,4).astype(np.int32)
        idx = groups @ np.array([1,3,9,27])
        assert np.array_equal(((idx[...,None]+40)//[1,3,9,27])%3-1,groups)
        data.extend(idx.astype("i1").tobytes())
        metrics = {}
        for variant in ("separate","joint"):
            results = []
            size = 0
            for panel in np.split(w,4,axis=1):
                for part in np.split(panel,m if variant=="separate" else 1):
                    payload, cost = circuit(part,len(part)//ROWS)
                    data.extend(payload)
                    size += len(payload)
                    results.append(cost)
            metrics[variant+"_adds"] = sum(r[0] for r in results)
            metrics[variant+"_max_nodes"] = max(r[0] for r in results)
            metrics[variant+"_bytes"] = size+rows*2
        stats.append(dict(id=i,**meta,sha256=sha256(block).hexdigest(),
                          weights=w.size,v42_bytes=rows*30,dict_bytes=rows*34,
                          common=sum(r[1] for r in results),max_common=max(r[1] for r in results),
                          mix=sum(r[2] for r in results),residual=sum(r[3] for r in results),**metrics))
    assert cursor==len(raw)
    return bytes(data),stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",type=Path)
    parser.add_argument("--collect",action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    path = OUT/"blocks.ptq.xz"
    if args.collect:
        assert args.model
        OUT.mkdir(exist_ok=True)
        path.write_bytes(lzma.compress(sample(args.model)))
    raw = lzma.decompress(path.read_bytes())
    if args.model and not args.collect:
        assert raw==sample(args.model)
    data, records = programs(raw)
    (CACHE/"programs.bin").write_bytes(data)
    if args.collect:
        write(OUT/"blocks.csv",records)
        (OUT/"programs.sha256").write_text(sha256(data).hexdigest()+"\n")
    assert read(OUT/"blocks.csv")==[{k:str(v) for k,v in row.items()} for row in records]
    assert (OUT/"programs.sha256").read_text().strip()==sha256(data).hexdigest()
    print(len(records),"blocks,",sum(r["weights"] for r in records),"coefficients verified")


if __name__=="__main__":
    main()

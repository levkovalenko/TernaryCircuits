"""Recompute paired CPU and wall results for the V42-V44 experiments."""
from pathlib import Path
from statistics import median
from hashlib import sha256
import sys
root=Path(__file__).resolve().parent
cache=root/"cache"
sys.path.insert(0,str(root.parent))
from v25.report import read,write

def process(label,collect):
    small=label=="small"
    folder=root.parent/("v42" if small else "v44")/"out"
    variants=["seven42"] if small else ["direct43","prefix43","eight44","seven44"]
    w=len(variants)
    repeats=3 if small else 4
    expected=[variants[(s%w+s//w)%w] for s in range((repeats+1)*w)]
    ref={r["logits_sha256"] for r in read(root.parent/"v23/out/checks.csv") if r["mode"]=="vnni"}
    assert len(ref)==1
    control=[r for r in read(root.parent/"v23/out/vnni-2.csv") if r["run"]=="0"]
    original=read(root.parent/"v17/out/matrices.csv")
    alloc={r["name"]:int(r["rows"])*int(r["groups"])*(30 if small else 34) for r in original}
    assert len(alloc)==401
    counts_path=root.parent/"v43/out/eligibility.csv"
    if collect:
        log=(cache/f'{label}.log').read_text()
        packed=[line.split('PACK39,')[1].split(',') for line in log.splitlines() if 'PACK39,' in line]
        assert sorted(packed)==sorted([name,str(5 if small else 6),str(b)] for name,b in alloc.items())
        assert log.count("TC39 calls=401")==w*(2+7*repeats)
        assert [line.split('STEP,')[1].split(',')[0] for line in log.splitlines() if "STEP," in line]==expected
        counts=[line.split('ROUTE44,')[1].split(',') for line in log.splitlines() if "ROUTE44," in line]
        raw=read(cache/f'{label}.csv')
        saved=[]
    else:
        raw=read(folder/"runs.csv")
        saved=read(folder/"checks.csv")
        counts=[] if small else [list(r.values()) for r in read(counts_path)]
    assert len(raw)==w*(2+7*repeats) and len({r['core'] for r in raw})==1
    checks=[]; phases=[]
    step=0
    for i,mode in enumerate(expected):
        idx=i-w if i>=w else -1
        length=2 if idx==-1 else 7
        rows=raw[step:step+length]
        for j,r in enumerate(rows):
            assert r["mode"]==mode and int(r["run"])==idx
            for key in ("pos","count","input","top"): assert r[key]==control[j][key]
        step+=length
        if idx==-1: continue
        if collect:
            h=sha256()
            for j in range(7):
                b=(cache/f'{label}-{idx}-{j}.bin').read_bytes()
                assert len(b)==248320*4
                h.update(b)
            digest=h.hexdigest()
        else: digest=saved[idx]["logits_sha256"]
        assert digest in ref
        checks.append(dict(mode=mode,run=str(idx),logits_sha256=digest))
        for phase,tokens,part in [('prefill',5,rows[:1]),('decode',6,rows[1:])]:
            sums={k:round(sum(float(r[k]) for r in part),9)
                  for k in ("busy","wall","steal","queue","irq","idle","majflt")}
            phases.append(dict(mode=mode,run=idx,round=idx//w,phase=phase,active_tps=tokens/sums["busy"],
                               wall_tps=tokens/sums["wall"],**sums))
    if not small:
        assert len(counts)==len(raw)
        g=sum(int(r['groups']) for r in original)
        # Last-layer FFN is downstream of ggml_get_rows in qwen35.cpp.
        last=sum(int(r["groups"]) for r in original if r["name"]=="output.weight" or r["name"].startswith("blk.63.ffn_"))
        assert last==256
        hits=total=0
        for row,(mode,h,n,pairs) in zip(raw,counts):
            assert mode==row['mode']
            ncol=int(row["count"])
            assert int(n)==(8*((g-last)*ncol+last) if mode=='prefix43' else 0)
            assert int(pairs)==((g-last)*(ncol//2) if mode.endswith("44") else 0)
            assert 0<=int(h)<=int(n)
            if int(row["run"])>=0:
                hits+=int(h);total+=int(n)
        if collect:
            write(counts_path,[dict(zip(['mode','hits','slices','pairs'],r)) for r in counts])
        print('eligible',hits,'/',total,round(100*hits/total,6),'% including repeated inputs')
    if collect:
        write(folder/"runs.csv",raw)
        write(folder/"checks.csv",checks)
        write(folder/"phases.csv",phases)
    else:
        assert saved==checks
        assert read(folder/"phases.csv")==[{k:str(v) for k,v in row.items()} for row in phases]
    print(label,sum(alloc.values()),"bytes",len(checks),"passes",next(iter(ref)))
    print("mode prefill_CPU decode_CPU prefill_wall decode_wall faults")
    for mode in variants:
        data=[r for r in phases if r["mode"]==mode]
        print(mode,*(round(median(r[k] for r in data if r['phase']==phase),4)
                     for k in ("active_tps","wall_tps") for phase in ("prefill","decode")),
              sum(int(r["majflt"]) for r in data))
    if not small:
        for a,b in [('prefix43','direct43'),('seven44','eight44')]:
            for phase in ('prefill','decode'):
                for key in ('active_tps','wall_tps'):
                    t=[[r[key] for r in phases if r['mode']==v and r['phase']==phase] for v in (a,b)]
                    delta=[100*(x/y-1) for x,y in zip(*t)]
                    print(a,b,phase,key,round(median(delta),3),'%',sum(x>0 for x in delta),'/',repeats)
if __name__=="__main__":
    if "--collect" in sys.argv: process(sys.argv[1],True)
    else:
        for label in ("small","joint"): process(label,False)

"""Recompute #12 from raw samples. --collect also checks the actual FP32 dumps."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
from statistics import median

HERE=Path(__file__).resolve().parent
OUT=HERE/"out"
CACHE=HERE/"cache"
ROOT=HERE.parent
MODES=("leader","dict","owned","pair","hybrid","cache","stock")
CLOCKS=("busy","wall")
PHASES=("prefill","generation")
PLAN=[line.split() for line in (HERE/"plan.txt").read_text().splitlines()]
CASES=("cold","short","long","odd","legacy")
MIB=1<<20


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def table(name,rows,collect):
    path=OUT/name
    if collect:
        with path.open("w") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    assert read(path)==[{k:str(v) for k,v in row.items()} for row in rows],name


def inputs(collect):
    assert [(key,int(n),arm,int(gen)) for _,_,key,n,_,arm,gen in PLAN]==[
        ("short",16,"cold",4),("short",16,"warm",4),("long",32,"warm",40),
        ("odd",23,"warm",11),("long",32,"warm",40),("short",16,"warm",4),("legacy",1000,"warm",16)]
    legacy=(ROOT/"v58/out/prompt.ids").read_bytes()
    assert legacy==(ROOT/"v84/out/legacy.ids").read_bytes()
    if collect:
        assert legacy==(OUT/"legacy.ids").read_bytes()
    prior=[ROOT/f"{exp}/out/{key}.ids" for exp,keys in (
        ("aa","article code en fresh legacy museum river ru sql"),("ffn_flow","sample"),
        ("v45","prompt"),("v58","prompt continuation"),("v84","code en fresh legacy ru"))
        for key in keys.split()]
    new=[OUT/f"{key}.ids" for key in ("short","long","odd")]
    def windows(p):
        seq=list(map(int,p.read_text().split()))
        if p in new:
            assert len(seq)==dict(short=16,long=32,odd=23)[p.stem]
        return {tuple(seq[i:i+8]) for i in range(len(seq)-7)}
    rows=[]
    for a,b in [(a,b) for a in new for b in prior]+list(combinations(new,2)):
        overlap=len(windows(a)&windows(b))
        assert not overlap,(a,b,overlap)
        rows.append(dict(input=a.stem,reference=b.relative_to(ROOT),common_8grams=overlap))
    table("overlap.csv",rows,collect)


def logs(mode):
    rows=defaultdict(list)
    with (OUT/f"{mode}.log").open() as f:
        for kind,*rest in csv.reader(f):
            rows[kind].append(rest)
    return rows


def layout(mode,name):
    if mode in ("stock","leader","pair","dict","owned"):
        return dict(stock=0,leader=42,pair=57,dict=80,owned=80)[mode]
    if name=="output.weight" or name.startswith("blk.63.ffn_"):
        return 42 if mode=="hybrid" else 80
    return 57 if ".ffn_up." in name or ".ffn_gate." in name else 80


def memory(mode,data):
    sizes={r["name"]:int(r["rows"])*int(r["groups"]) for r in read(ROOT/"v17/out/matrices.csv")}
    assert len(sizes)==401 and sum(sizes.values())*28==5599641600
    assert data["RESET"]==[["1"]]
    page,reserved,union,resident=map(int,data["PAGES"][0])
    rounded=lambda n:(n+page-1)//page*page
    assert page==4096 and reserved<=union and resident<=union and not (union%page or resident%page)
    assert len(data["SPAN"])==401 and {x[0] for x in data["SPAN"]}==sizes.keys()
    formats=Counter()
    for name,native,span,offset in data["SPAN"]:
        fmt=layout(mode,name)
        formats[fmt]+=1
        assert int(native)==28*sizes[name] and int(offset)==0
        assert int(span)==sizes[name]*(30 if fmt==42 else 28)
    assert sum(int(x[2]) for x in data["SPAN"])==reserved
    load=float(data["LOAD"][0][0])
    init=float(data["INIT"][0][0])
    assert load>0 and init>0
    used=dictionaries=pack=side=0
    if mode in ("stock","leader"):
        assert not data["STORE"] and not data["BANK"]
        used=reserved
    else:
        assert len(data["STORE"])==401 and {x[0] for x in data["STORE"]}==sizes.keys()
        for name,*rest in data["STORE"]:
            fmt,span,n,d,extra,ns=map(int,rest)
            assert fmt==layout(mode,name) and span==sizes[name]*(30 if fmt==42 else 28)
            if fmt==80:
                assert 4<=d<=8194 and d%2==0 and n==27*sizes[name]+d<=span
            else:
                assert d==0 and n==span
            assert ns>0 and extra==(rounded(n) if mode=="owned" else 0)
            used+=n
            dictionaries+=d
            side+=extra
            pack+=ns
        assert 0<pack*1e-9<load
        if mode in ("dict","owned"):
            assert used==5401113474 and dictionaries==1459074
        assert len(data["FREE"])==1 and data["FREE"][0][:2]==["0","0"]
    mem=data["MEM"]
    plan=PLAN[:-1] if mode=="stock" else PLAN
    assert [r[0] for r in mem]==["before","loaded","context"]+[r[2] for r in plan]+["end","freed"]
    assert all(min(int(r[1]),int(r[3]))>=int(r[2])>0 and int(r[4])>=int(r[5])>0 for r in mem)
    banks=data["BANK"]
    extra_res=live=peak=hits=miss=conv=pressure=invalid=evict=evictions=low=0
    if banks:
        assert banks[0]==["before"]+["0"]*13
        banks=banks[1:]
        assert [r[0] for r in banks]==[r[0] for r in mem[1:]]
        assert all(int(r[1])==401 and int(r[2])==side for r in banks[:-1])
        assert all(int(r[4])==int(r[5])<=int(r[6])<=416*MIB for r in banks)
        assert banks[-1][1:6]==["0"]*5
        extra_res=int(banks[0][3])
        assert extra_res==side
        live,_,peak,hits,miss,_,_,conv=map(int,banks[-3][4:12])
        if mode=="cache":
            target=sum(rounded(sizes[name]*36) for name in sizes if layout("hybrid",name)==42)
            assert live==peak==target and miss==4 and hits>0 and conv>0
            assert all(int(r[9])==int(r[10])==0 for r in banks[:-2])
            low,high,pressure=map(int,data["TOP"][0])
            assert low<=64*MIB and high==target
            evictions,invalidations,converted,evict,invalid=map(int,banks[-1][9:])
            assert evictions==int(banks[-1][8])-miss>0 and invalidations==4
            assert 0<converted-conv+evict<=pressure and 0<invalid<=int(data["FREE"][0][2])
        else:
            assert not data["TOP"] and all(not any(map(int,r[4:])) for r in banks)
    assert used<=resident+extra_res
    loaded,end=mem[1],mem[-2]
    hwm=int((OUT/f"{mode}.rss_kib").read_text())
    run_peak=max([int(x[3]) for x in mem[2:-1]]+[int(x[3]) for x in data["STEP"]])
    assert hwm>0 and int(mem[-1][4])<int(loaded[4])
    return dict(mode=mode,gguf_bytes=5993834848,original_projections=5599641600,
        v42=formats[42],v57=formats[57],v80=formats[80],payload=used,dict_bytes=dictionaries,
        ggml=reserved,union_pages_bytes=union,resident_ggml=resident,side_rounded=side,
        side_guards=401*page if side else 0,side_resident=extra_res,projection_resident=resident+extra_res,
        page_over_payload=resident+extra_res-used,load_vm_kib=loaded[1],load_rss_kib=loaded[4],
        load_pss_kib=loaded[5],load_peak_kib=loaded[3],run_peak_kib=run_peak,end_pss_kib=end[5],
        freed_rss_kib=mem[-1][4],ru_maxrss_kib=hwm,load_s=load,init_s=init,
        pack_ns=pack if banks else "",cache_peak=peak,cache_hits=hits,cache_misses=miss,
        fill_ns=conv,pressure_low=low,pressure_ns=pressure,evictions=evictions,evict_ns=evict,
        invalidate_ns=invalid,release_ns=data["FREE"][0][2] if banks else "")


def buffers(mode,collect):
    if collect:
        log=(CACHE/f"{mode}.log").read_text()
        entries=re.findall(r"(CPU(?:_REPACK)?) +(model|output|KV|RS|compute) buffer size = +([.0-9]+) MiB",log)
        result={f"{kind}_{role}":value for kind,role,value in entries}
        assert len(entries)==len(result)
        return dict(mode=mode,**{k:result.get(k,"0") for k in (
            "CPU_model","CPU_REPACK_model","CPU_output","CPU_KV","CPU_RS","CPU_compute")})
    return next(r for r in read(OUT/"buffers_mib.csv") if r["mode"]==mode)


def phases(mode,data,collect,checks,originals):
    samples=read(OUT/f"{mode}.csv")
    plan=PLAN[:-1] if mode=="stock" else PLAN
    assert data["START"]==[[i,s,k,a] for i,s,k,_,_,a,_ in plan]
    assert data["DONE"]==[[i] for i,*_ in plan]
    assert [(r["run"],r["pos"]) for r in samples]==[(i,p) for i,p,*_ in data["STEP"]]
    assert all(r["core"]=="2" and float(r["wall"])>0 and float(r["busy"])>0 for r in samples)
    warm=[int(r["count"]) for r in samples if r["run"]=="-1"]
    assert warm==([] if mode=="stock" else [16,1])
    assert set(r["run"] for r in samples)=={x[0] for x in plan}|({"-1"} if warm else set())
    archive=[r for r in read(ROOT/"scheduler/out/checks.csv") if r["build"]=="leader"]
    rows=[]
    for run,_,key,n,_,arm,num in plan:
        case=key if arm=="warm" else "cold"
        steps=[r for r in samples if r["run"]==run]
        lengths=[min(128,int(n)-j) for j in range(0,int(n),128)]
        positions=list(range(len(lengths)))+list(range(8,8+int(num)))
        assert [int(r["pos"]) for r in steps]==positions
        assert [int(r["count"]) for r in steps]==lengths+[1]*int(num)
        if key=="legacy":
            assert [r["input"] for r in steps[8:]]==(ROOT/"v58/out/continuation.ids").read_text().split()
        for j,r in enumerate(steps):
            assert r["mode"]==arm and 0<=int(r["top"])<248320
            assert r["input"]==("-1" if j<len(lengths) else steps[j-1]["top"])
            pos=r["pos"]
            if collect:
                buf=(CACHE/f"{mode}-{run}-{pos}.bin").read_bytes()
                assert len(buf)==248320*4
                if mode not in ("stock","leader"):
                    assert buf==(CACHE/f"leader-{run}-{pos}.bin").read_bytes(),(mode,run,pos)
                digest=sha256(buf).hexdigest()
            else:
                digest=originals[len(checks)]["sha256"]
            assert re.fullmatch("[0-9a-f]{64}",digest)
            if key=="legacy":
                assert (pos,r["top"],digest)==tuple(archive[j][k] for k in ("pos","top","sha256"))
            checks.append(dict(mode=mode,run=run,pos=pos,top=r["top"],sha256=digest))
        # Read the maximum over observations too. On this host the kernel
        # reports small decreases between close VmHWM samples.
        peak=max([int(x[3]) for x in data["MEM"][2:4+int(run)]]+
                 [int(x[3]) for x in data["STEP"] if 0<=int(x[0])<=int(run)
                  or (x[0]=="-1" and key=="legacy")])
        for phase,part in zip(PHASES,(steps[:len(lengths)],steps[len(lengths):])):
            tokens=sum(int(r["count"]) for r in part)
            totals={k:round(sum(float(r[k]) for r in part),9)
                    for k in ("busy","wall","steal","majflt","queue")}
            rows.append(dict(mode=mode,case=case,run=run,phase=phase,tokens=tokens,peak_kib=peak,
                             **totals,**{k+"_tps":f"{tokens/totals[k]:.9f}" for k in CLOCKS}))
    return rows


def compare(checks):
    known={}
    for row in checks:
        mode,run,pos,top,digest=row.values()
        key=mode,PLAN[int(run)][2],pos
        assert known.setdefault(key,(top,digest))==(top,digest),key
        if mode!="stock":
            assert known["leader",key[1],pos]==(top,digest)
    pairs=[(value,known["leader",key,pos]) for (m,key,pos),value in known.items() if m=="stock"]
    assert len(pairs) in (0,58)
    return sum(a[0]==b[0] for a,b in pairs),sum(a==b for a,b in pairs)


def dominance(points):
    return {m for m,x in points.items()
            if not any(all(a<=b for a,b in zip(y,x)) and y!=x for y in points.values())}


def frontier(rows,budgets):
    # Warm cases use per-process high water mark up to the last repetition.
    # Cold includes the load peak and one-time load + context initialization.
    result=[]
    costs={r["mode"]:r for r in budgets}
    for case in CASES:
        group=[r for r in rows if r["case"]==case]
        points={}
        for m,b in costs.items():
            bucket=[r for r in group if r["mode"]==m]
            if not bucket:
                continue
            p,g=[median(r["wall"] for r in bucket if r["phase"]==phase) for phase in PHASES]
            kib=max(r["peak_kib"] for r in bucket)
            if case=="cold":
                p+=b["load_s"]+b["init_s"]
                kib=max(kib,int(b["load_peak_kib"]))
            points[m]=(p,g,kib)
        all_best=dominance(points)
        internal=dominance({m:x for m,x in points.items() if m!="stock"})
        for m,(p,g,kib) in points.items():
            controls=dominance({k:v for k,v in points.items() if k in ("leader","pair",m)})
            result.append(dict(case=case,mode=m,first_s=f"{p:.9f}",generation_s=f"{g:.9f}",
                peak_kib=kib,pareto_all=int(m in all_best),pareto_internal=int(m in internal),
                vs_pair_leader=int(m in controls)))
    return result


def diagnostic():
    d=OUT/"diagnostics"
    for stem in ("interrupted","interrupted2","interrupted3"):
        assert [x["run"] for x in read(d/(stem+".csv"))]==["-1","-1"]
        assert (d/(stem+".log")).read_text().endswith("SIGKILL: 9\n")
    raw=read(d/"single_pair.csv")[2:]
    ref=[x for x in read(ROOT/"scheduler/out/checks.csv") if x["build"]=="leader"]
    hashes=read(d/"single_checks.csv")
    assert len(raw)==len(hashes)==88
    assert [(int(r["run"]),int(r["pos"])) for r in raw]==(
        [(0,i) for i in range(8)]+[(r,j) for r in range(5) for j in range(8,24)])
    for sample,check in zip(raw,hashes):
        assert all(sample[key]==check[key] for key in ("run","pos","top"))
        expected=ref[int(sample["pos"])]
        assert check["sha256"]==expected["sha256"] and sample["top"]==expected["top"]
    return [16/sum(float(x["wall"]) for x in raw[8+16*r:24+16*r]) for r in range(5)]


def repeated(collect):
    """The extra run shares a prefill only within each of the two processes."""
    checks=[]
    rows=[]
    archive=[r for r in read(ROOT/"scheduler/out/checks.csv") if r["build"]=="leader"]
    ids=(ROOT/"v58/out/continuation.ids").read_text().split()
    originals=None if collect else read(OUT/"repeat_checks.csv")
    for mode in ("leader","pair"):
        name=f"repeat_{mode}"
        if not (OUT/f"{name}.csv").exists():
            assert mode=="pair" and (OUT/"diagnostics/pair_interrupted.log").is_file()
            continue
        raw=read(OUT/f"{name}.csv")
        data=logs(name)
        assert [(r["run"],r["pos"]) for r in raw]==[(i,p) for i,p,*_ in data["STEP"]]
        assert 26<=len(raw)<=90
        assert [int(r["count"]) for r in raw]==[16,1]+[128]*7+[104]+[1]*(len(raw)-10)
        assert int(data["PAGES"][0][1])==(5599641600 if mode=="pair" else 5999616000)
        if data["DONE"]:
            assert len(raw)==90 and data["DONE"]==[["0"]] and int((OUT/f"{name}.rss_kib").read_text())>0
        else:
            assert data["SIGKILL: 9"]==[[]] and len(raw)<90
        assert all(r["core"]=="2" and r["mode"]=="warm" for r in raw)
        assert [(r["run"],r["pos"]) for r in raw[:2]]==[("-1","0"),("-1","1")]
        groups=[raw[2:10]]+[raw[10+j*16:26+j*16] for j in range(5)]
        for idx,part in enumerate(groups):
            if not part:
                continue
            phase=PHASES[int(idx>0)]
            run=max(0,idx-1)
            assert all(int(s["run"])==run for s in part)
            assert [int(s["pos"]) for s in part]==list(range(8,8+len(part)) if idx else range(8))
            if idx:
                assert [s["input"] for s in part]==ids[:len(part)]
            for s in part:
                pos=int(s["pos"])
                if collect:
                    buf=(CACHE/f"{name}-{run}-{pos}.bin").read_bytes()
                    assert buf==(CACHE/f"leader-6-{pos}.bin").read_bytes()
                    digest=sha256(buf).hexdigest()
                else:
                    digest=originals[len(checks)]["sha256"]
                assert archive[pos]["sha256"]==digest and archive[pos]["top"]==s["top"]
                checks.append(dict(mode=mode,run=run,pos=pos,top=s["top"],sha256=digest))
            if idx and len(part)<16:
                continue  # retain the observed logits, exclude the incomplete timing
            tokens=sum(int(s["count"]) for s in part)
            times={k:round(sum(float(s[k]) for s in part),9) for k in ("busy","wall","steal","majflt")}
            rows.append(dict(mode=mode,phase=phase,run=run,tokens=tokens,**times,
                             **{k+"_tps":f"{tokens/times[k]:.9f}" for k in CLOCKS}))
    table("repeat_checks.csv",checks,collect)
    table("repeat_phases.csv",rows,collect)


def main(collect):
    inputs(collect)
    diagnostic()
    registry,test=(OUT/"bounds.log").read_text().splitlines()
    assert registry=="REGISTRY,72,80,16,96" and test.startswith("PASS dictionary limits, 49152 groups")
    rows,checks,budgets,buff=[],[],[],[]
    originals=None if collect else read(OUT/"checks.csv")
    for mode in MODES:
        data=logs(mode)
        budgets.append(memory(mode,data))
        rows.extend(phases(mode,data,collect,checks,originals))
        buffer=buffers(mode,collect)
        assert all(float(buffer[k])>0 for k in ("CPU_model","CPU_output","CPU_KV","CPU_RS","CPU_compute"))
        if mode!="stock":
            assert abs(float(buffer["CPU_REPACK_model"])-budgets[-1]["ggml"]/MIB)<0.01
        buff.append(buffer)
    table("buffers_mib.csv",buff,collect)
    table("checks.csv",checks,collect)
    table("phases.csv",rows,collect)
    table("memory.csv",budgets,collect)
    table("frontier.csv",frontier(rows,budgets),collect)
    assert len(checks)==6*133+109
    print("Verified 6 × 133 exact vectors, 109 Prism observations, 401 projections per run.")
    print("Matching Prism top and full vectors on 58 unique new steps:",compare(checks))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--collect",action="store_true")
    collect=parser.parse_args().collect
    main(collect)
    repeated(collect)

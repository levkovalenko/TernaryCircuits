"""Verify the frozen design, every observed vector and each time decomposition."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import re
from statistics import median

from plan import keys, order

OUT=Path("out")
ROOT=Path("..")
CACHE=Path("cache")
ARMS=("C","A","B","AB")
MODES=("stock","ref",*ARMS)
FRESH=("riverbank","sensors")
SCENARIOS=tuple((source,n) for source in FRESH for n in (4,24))+(("legacy",16),)
CLOCKS=("busy","wall")
PHASES=("prefill","generation","total")
BUDGETS=(5950,6000,6040,6144,6500,7168,7680,8192)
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


def series():
    grid=order()
    assert len(grid)==len(ARMS)
    assert all(sorted(row)==sorted(ARMS) for row in grid+list(zip(*grid)))
    pairs=[p for row in grid for p in zip(row,row[1:])]
    assert sorted(pairs)==sorted(permutations(ARMS,2))
    labels=["ref0"]+[arm+str(r) for r,row in enumerate(grid) for arm in row]+["ref1"]
    assert [r["label"] for r in read(OUT/"order.csv")]==labels
    return ["stock",*labels,"stockend"]


def mode(label):
    return "stock" if label.startswith("stock") else label[:-1]


def inputs(collect):
    sources=[ROOT/f"{exp}/out/{key}.ids" for exp,names in (
        ("aa","article code en fresh legacy museum river ru sql"),("ffn_flow","sample"),
        ("v45","prompt"),("v58","prompt continuation"),("v84","code en fresh legacy ru"),
        ("storage","short long odd")) for key in names.split()]
    new=[OUT/f"{key}.ids" for key in FRESH]
    if collect:
        for i,k in enumerate(FRESH):
            new[i].write_bytes((CACHE/f"stock-{i}.ids").read_bytes())
    for path in new:
        assert len(path.read_text().split())==16
    def grams(p):
        seq=list(map(int,p.read_text().split()))
        return {tuple(seq[i:i+8]) for i in range(len(seq)-7)}
    rows=[]
    for a,b in [(a,b) for a in new for b in sources]+list(combinations(new,2)):
        overlap=len(grams(a)&grams(b))
        assert not overlap,(a,b,overlap)
        rows.append(dict(source=a.stem,reference=b.resolve().relative_to(ROOT.resolve()),common_8grams=overlap))
    assert len(rows)==43
    table("overlap.csv",rows,collect)
    assert (ROOT/"v58/out/prompt.ids").read_bytes()==(ROOT/"v84/out/legacy.ids").read_bytes()


def records(path):
    with path.open() as f:
        return list(csv.reader(f))


def layout(arm,name):
    if arm=="ref":
        return 42
    if arm=="stock":
        return 0
    if name.startswith("blk.63.ffn_") or name=="output.weight":
        return 42 if "B" in arm else 80
    if (".ffn_gate." in name or ".ffn_up." in name) and "A" in arm:
        return 57
    return 80


def manifest(collect):
    matrices=read(ROOT/"v17/out/matrices.csv")
    assert len(matrices)==401
    dictionaries={r[1]:int(r[5]) for r in records(ROOT/"storage/out/dict.log") if r[0]=="STORE"}
    assert len(dictionaries)==401
    rows=[]
    for arm in MODES:
        for m in matrices:
            name=m["name"]
            groups=int(m["rows"])*int(m["groups"])
            fmt=layout(arm,name)
            scale=dictionaries[name] if fmt==80 else 0
            reserve=groups*(30 if fmt==42 else 28)
            used=groups*27+scale if fmt==80 else reserve
            assert used<=reserve
            rows.append(dict(mode=arm,name=name,format=fmt,reserved=reserve,used=used,dict_bytes=scale))
    table("layout.csv",rows,collect)
    result={arm:{r["name"]:r for r in rows if r["mode"]==arm} for arm in MODES}
    for arm in ARMS:
        cnt=Counter(r["format"] for r in result[arm].values())
        assert cnt[57]==(126 if "A" in arm else 0) and cnt[42]==(4 if "B" in arm else 0)
    return result


def eventlog(label):
    d=defaultdict(list)
    for k,*rest in records(OUT/f"{label}.log"):
        d[k].append(rest)
    return d


def resource(label,layout_rows,data,collect):
    arm=mode(label)
    total=sum(r["reserved"] for r in layout_rows.values())
    used=sum(r["used"] for r in layout_rows.values())
    assert data["RESET"]==[["1"]]
    page,n,union,resident=map(int,data["PAGES"][0])
    assert n==total and page==4096 and 0<=resident<=union and union>=total
    if arm!="stock":
        assert len(data["ARENA"])==1
        size,anon,file=map(int,data["ARENA"][0])
        assert size==total==anon+file and 1536*MIB<=file<1536*MIB+page
    else:
        assert not data["ARENA"]
        anon=file=0
    if arm in ARMS:
        assert data["FREE"][0][:2]==["0","0"]
        assert [x[1] for x in data["BANK"]]==["0"]+["401"]*(3+len(keys(label)))+["0"]
        assert all(not any(map(int,row[2:])) for row in data["BANK"])
    if collect:
        text=(CACHE/f"{label}.log").read_text()
        spans=[line.split(",") for line in text.splitlines() if line.startswith("SPAN,")]
        assert len(spans)==401 and {x[1] for x in spans}==layout_rows.keys()
        for _,name,native,span,offset in spans:
            assert int(span)==layout_rows[name]["reserved"]>=int(native) and int(offset)%(32 if arm=="stock" else 64)==0
        stored=[line.split(",") for line in text.splitlines() if line.startswith("STORE,")]
        if arm in ARMS:
            assert len(stored)==401 and {x[1] for x in stored}==layout_rows.keys()
            for _,name,*values in stored:
                r=layout_rows[name]
                assert list(map(int,values[:5]))==[r["format"],r["reserved"],r["used"],r["dict_bytes"],0]
        else:
            assert not stored
        buffers=dict(re.findall(r"CPU +(output|KV|RS|compute) buffer size = +([.0-9]+) MiB",text))
        assert buffers=={"output":"0.95","KV":"80.00","RS":"149.62","compute":"134.07"}
    mem=data["MEM"]
    assert [r[0] for r in mem]==["before","loaded","context",*keys(label),"end","freed"]
    assert all(int(x[3])>=int(x[2])>0 for x in mem)
    assert int(mem[-1][2])<int(mem[1][2])
    reported=int((OUT/f"{label}.rss_kib").read_text())
    # Include teardown. Linux can report a higher peak while releasing mappings.
    peak=max(reported,max(int(r[3]) for r in mem[2:]+data["STEP"]))
    overall=max(int(mem[1][3]),peak)
    return dict(label=label,mode=arm,payload=used,reserved=total,anonymous_arena=anon,
                file_arena=file,pages_after_load=resident,load_kib=mem[1][3],run_kib=peak,
                peak_kib=overall,
                sampled_kib=max(int(r[2]) for r in data["STEP"] if r[0]!="-1"),
                reported_after_reset_kib=reported,
                load_s=data["LOAD"][0][0],init_s=data["INIT"][0][0])


def validate_one(label,events,checks,saved,collect,archive):
    samples=read(OUT/f"{label}.csv")
    assert [(r["run"],r["pos"]) for r in samples]==[(i,p) for i,p,*_ in events["STEP"]]
    src=keys(label)
    assert [r[2] for r in events["START"]]==src
    assert [r[0] for r in events["DONE"]]==list(map(str,range(len(src))))
    assert [int(r["count"]) for r in samples if r["run"]=="-1"]==[16,1]*(1+int("legacy" in src))
    assert all(r["core"]=="2" and r["mode"]=="warm" and float(r["wall"])>0 and
               float(r["busy"])>0 and -1<=int(r["run"])<len(src) for r in samples)
    phase_rows=[]
    for i,k in enumerate(src):
        arm=mode(label)
        rep=src[:i].count(k)+2*(label=="stockend") if arm=="stock" else int(label[-1])
        part=[r for r in samples if int(r["run"])==i]
        legacy=k=="legacy"
        sizes=[128]*7+[104] if legacy else [16]
        count=16 if legacy else 24
        assert [int(r["pos"]) for r in part]==list(range(len(sizes)))+list(range(8,8+count))
        assert [int(r["count"]) for r in part]==sizes+[1]*count
        if collect:
            source=ROOT/"v58/out/prompt.ids" if legacy else OUT/f"{k}.ids"
            assert (CACHE/f"{label}-{i}.ids").read_bytes()==source.read_bytes()
        if legacy:
            assert [r["input"] for r in part[8:]]==(ROOT/"v58/out/continuation.ids").read_text().split()
        for j,r in enumerate(part):
            pos=int(r["pos"])
            assert r["input"]==("-1" if pos<8 else part[j-1]["top"])
            assert 0<=int(r["top"])<248320
            if collect:
                buf=(CACHE/f"{label}-{i}-{pos}.bin").read_bytes()
                assert len(buf)==248320*4
                if arm!="stock":
                    ref=keys("ref0").index(k)
                    assert buf==(CACHE/f"ref0-{ref}-{pos}.bin").read_bytes(),(label,k,pos)
                digest=sha256(buf).hexdigest()
            else:
                digest=saved[len(checks)]["sha256"]
            assert re.fullmatch("[0-9a-f]{64}",digest)
            if legacy:
                expected=archive["stock_trace" if arm=="stock" else "leader",pos]
                assert expected==(r["top"],digest),(label,k,pos)
            checks.append(dict(label=label,mode=arm,source=k,rep=rep,pos=pos,top=r["top"],sha256=digest))
        for phase,block in [("P",part[:len(sizes)])]+[("G"+str(length),part[len(sizes):len(sizes)+length])
                                                     for length in ((16,) if legacy else (4,24))]:
            totals={field:round(sum(float(s[field]) for s in block),9)
                    for field in ("busy","wall","steal","majflt","queue")}
            tokens=sum(int(s["count"]) for s in block)
            phase_rows.append(dict(label=label,mode=arm,source=k,rep=rep,phase=phase,tokens=tokens,**totals,
                                   **{c+"_tps":f"{tokens/totals[c]:.9f}" for c in CLOCKS}))
    return phase_rows


def quality(checks,collect):
    seen={}
    for c in checks:
        key=(c["mode"],c["source"],c["pos"])
        value=c["top"],c["sha256"]
        assert seen.setdefault(key,value)==value
    rows=[]
    for arm in MODES:
        for source in (*FRESH,"legacy"):
            group=[c for c in checks if (c["mode"],c["source"])==(arm,source)]
            same=top=0
            for c in group:
                winner,digest=seen["ref",source,c["pos"]]
                same+=digest==c["sha256"]
                top+=winner==c["top"]
            assert len(group)>0
            if arm!="stock":
                assert top==same==len(group)
            rows.append(dict(mode=arm,source=source,steps=len(group),top_equal=top,bit_equal=same))
    table("quality.csv",rows,collect)


def factorial(t):
    c,a,b,ab=(t[m] for m in ARMS)
    da,db,joint=c-a,c-b,c-ab
    return dict(a=da,b=db,expected=da+db,joint=joint,interaction=joint-da-db,
                b_after_a=a-ab,a_after_b=b-ab)


def contrast(rows):
    by=defaultdict(dict)
    for r in rows:
        by[r["source"],r["mode"],r["rep"]][r["phase"]]=r
    result=[]
    for source,length in SCENARIOS:
        for j in range(1 if source=="legacy" else 4):
            for clock in CLOCKS:
                p={m:by[source,m,j]["P"][clock] for m in ARMS}
                g={m:by[source,m,j]["G"+str(length)][clock] for m in ARMS}
                for phase,t in zip(PHASES,(p,g,{m:p[m]+g[m] for m in ARMS})):
                    if length==24 and phase=="prefill":
                        continue  # same prefill is already represented by the short view
                    result.append(dict(source=source,length=0 if phase=="prefill" else length,
                        round=j,phase=phase,clock=clock,
                        **{k:f"{v:.9f}" for k,v in {**t,**factorial(t)}.items()}))
    return result


def frontier(points):
    """Minimise P, G and peak RSS. Ties remain on the frontier."""
    return {m for m,x in points.items()
            if not any(x!=y and all(b<=a for a,b in zip(x,y)) for y in points.values())}


def choose(exact,combined,budget):
    """The measured peak must fit. A smaller sampled RSS does not qualify."""
    allowed=[m for m,point in exact.items() if point[2]<=budget*1024]
    return min(allowed,key=combined.get,default="")


def decisions(rows,memory,collect):
    summary,choices=[],[]
    for source,length in SCENARIOS:
        data=[r for r in rows if r["source"]==source]
        for clock in CLOCKS:
            points={}
            combined={}
            for arm in MODES:
                group=[r for r in data if r["mode"]==arm]
                p=[r[clock] for r in group if r["phase"]=="P"]
                g=[r[clock] for r in group if r["phase"]==f"G{length}"]
                combined[arm]=median(x+y for x,y in zip(p,g,strict=True))
                peak=max(b["peak_kib"] for b in memory if b["mode"]==arm)
                points[arm]=(median(p),median(g),peak)
            exact={m:v for m,v in points.items() if m!="stock"}
            best=frontier(exact)
            grid=frontier({m:points[m] for m in ARMS})
            for m,(p,g,peak) in points.items():
                summary.append(dict(source=source,length=length,clock=clock,mode=m,
                    prefill_s=f"{p:.9f}",generation_s=f"{g:.9f}",total_s=f"{combined[m]:.9f}",
                    peak_kib=peak,front_exact=int(m in best),front_factorial=int(m in grid)))
            for budget in BUDGETS:
                decision=choose(exact,combined,budget)
                choices.append(dict(source=source,length=length,clock=clock,budget_mib=budget,mode=decision,
                    seconds=f"{combined[decision]:.9f}" if decision else ""))
    table("frontier.csv",summary,collect)
    table("budgets.csv",choices,collect)


def probe(collect):
    targets={f"blk.{layer}.ffn_{family}.weight" for layer in (0,47,63) for family in ("gate","up")}
    targets.update(("blk.63.ffn_down.weight","output.weight"))
    checked=set()
    serial={}
    grouped=defaultdict(dict)
    grid=order()
    for kind,width,*tail in records(OUT/"probe.log"):
        n=int(width)
        assert n in (1,16)
        if kind=="CHECK":
            name,size=tail
            assert name in targets and (n,name) not in checked
            rows=248320 if name=="output.weight" else 5120 if "down" in name else 17408
            assert int(size)==rows*(n if layout("A",name)==57 else 1)
            checked.add((n,name))
        elif kind=="ONE":
            rep,name,opt,cpu,wall=tail
            key=n,name,int(rep),int(opt)
            assert name in targets and key not in serial and int(rep) in range(8) and int(opt) in (0,1)
            assert min(int(cpu),int(wall))>0
            serial[key]=(int(cpu)*1e-9,int(wall)*1e-9)
        else:
            assert kind=="TIME"
            rep,slot,arm,method,cpu,wall=tail
            j=int(rep)
            assert j in range(8) and grid[j%4][int(slot)]==arm
            assert method in ("adjacent","alternating") and min(int(cpu),int(wall))>0
            assert arm not in grouped[n,method,j]
            # Each timed block covers exactly two passes through all eight matrices.
            grouped[n,method,j][arm]=(int(cpu)*0.5e-9,int(wall)*0.5e-9)
    assert len(checked)==16 and len(serial)==256 and len(grouped)==32
    result=[]
    for n in (1,16):
        for j in range(8):
            group=grouped[n,"isolated",j]
            for arm in ARMS:
                group[arm]=tuple(sum(serial[n,name,j,int(layout(arm,name)!=80)][t]
                                     for name in sorted(targets)) for t in (0,1))
    for (n,method,rep),group in sorted(grouped.items()):
        assert set(group)==set(ARMS)
        for t,clock in enumerate(("thread","wall")):
            times={m:group[m][t] for m in ARMS}
            result.append(dict(width=n,method=method,round=rep,clock=clock,
                **{k:f"{v*1000:.7f}" for k,v in {**times,**factorial(times)}.items()}))
    table("probe_ms.csv",result,collect)


def main(collect):
    inputs(collect)
    probe(collect)
    layouts=manifest(collect)
    archive={(r["build"],int(r["pos"])):(r["top"],r["sha256"])
             for r in read(ROOT/"scheduler/out/checks.csv")}
    checks,rows,memory=[],[],[]
    saved=None if collect else read(OUT/"checks.csv")
    for label in series():
        events=eventlog(label)
        memory.append(resource(label,layouts[mode(label)],events,collect))
        rows.extend(validate_one(label,events,checks,saved,collect,archive))
    table("checks.csv",checks,collect)
    table("phases.csv",rows,collect)
    table("memory.csv",memory,collect)
    quality(checks,collect)
    interactions=contrast(rows)
    table("interactions.csv",interactions,collect)
    decisions(rows,memory,collect)
    assert len(checks)==124+100+124+4*(74+50*3)
    print("Validated 4 balanced rounds, 2 fresh inputs, V58, 401 matrices,",len(checks),"logit vectors.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--collect",action="store_true")
    main(parser.parse_args().collect)

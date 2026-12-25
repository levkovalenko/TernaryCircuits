"""Reconcile each archived 16-step decode first, then aggregate exclusive totals."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

root=Path(__file__).resolve().parent
archive=root.parent/'v48/out'
sys.path.insert(0,str(root.parent))
from v25.report import read,write


def calculate():
    calls=read(archive/'runs.csv')[10:202]
    matrices=read(archive/'profile.csv')
    weights=read(root.parent/'v17/out/matrices.csv')
    assert len(calls)==192
    assert len(matrices)==len(weights)==401
    assert {r['name'] for r in matrices}=={r['name'] for r in weights}
    family=defaultdict(list)
    for r in matrices:
        family[r['name'].split('.')[-2]].append(r)
    result=[]
    for run in range(12):
        batch=calls[run*16:run*16+16]
        mode=batch[0]['mode']
        assert all(r['mode']==mode and int(r['run'])==run and int(r['count'])==1 for r in batch)
        wall=sum(round(1e9*float(r['wall'])) for r in batch)
        spent={name:sum(int(r[f'run{run}_ns']) for r in rows) for name,rows in family.items()}
        spent['unassigned']=wall-sum(spent.values())
        assert spent['unassigned']>=0 and sum(spent.values())==wall
        for group,value in spent.items():
            result.append(dict(run=run,mode=mode,group=group,matrices=len(family.get(group,[])),
                               steps=16,total_ns=wall,group_ns=value))
    return result


def estimate(rows):
    for mode in ('base','fused'):
        subset=[r for r in rows if r['mode']==mode]
        assert len({r['run'] for r in subset})==6
        groups=sorted({r['group'] for r in subset})
        ffn=[g for g in groups if g.startswith('ffn_')]
        assert len(ffn)==3
        projections=[g for g in groups if g!='unassigned']
        views={g:[g] for g in groups}
        views.update(gate_up=['ffn_gate','ffn_up'],all_ffn=ffn,all_projections=projections)
        for group,parts in views.items():
            ratios,ms=[],[]
            for run in sorted({r['run'] for r in subset}):
                lines=[r for r in subset if r['run']==run and r['group'] in parts]
                assert len(lines)==len(parts)
                value=sum(r['group_ns'] for r in lines)
                ms.append(value/16e6)
                ratios.append(value/lines[0]['total_ns'])
            f=median(ratios)
            yield dict(mode=mode,group=group,ms=median(ms),fraction=f,lo=min(ratios),hi=max(ratios),
                       twice=1/(1-f/2),ceiling=1/(1-f),save_ms=median(ms)/2)


def main():
    raw=calculate()
    if '--collect' in sys.argv:
        write(root/'out/exclusive.csv',raw)
    else:
        assert read(root/'out/exclusive.csv')==[{k:str(v) for k,v in r.items()} for r in raw]
    print('group ms_per_token share_pct [min,max] half_cost_ms_saved speedup_at_2x ceiling')
    for mode in ('base','fused'):
        print(mode)
        for r in sorted(estimate(raw),key=lambda q:-q['fraction']):
            if r['mode']!=mode: continue
            print(r['group'],f"{r['ms']:.3f} {100*r['fraction']:.3f} "
                  f"[{100*r['lo']:.3f},{100*r['hi']:.3f}] {r['save_ms']:.3f} "
                  f"{r['twice']:.4f} {r['ceiling']:.4f}")


if __name__=='__main__': main()

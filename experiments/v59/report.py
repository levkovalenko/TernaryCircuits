"""Recompute paired sweep times from raw records for v59-v61."""
import csv
from collections import Counter
from pathlib import Path
from statistics import median
import sys


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def report(path):
    root = Path(path).resolve()
    cases = read(root/'out/runs.csv')
    if root.name=='v59':
        costs = read(root/'out/costs.csv')
        direct = int(costs[-1]['adds'])
        print('threshold shared adds saved_pct program_bytes')
        for r in costs:
            s,a,t,z = [int(r[k]) for k in ('shared','adds','terms','bytes')]
            assert a==s+t-321*4*64 and z==4*s+2*t+66*321*4
            print(r['threshold'],s,a,f'{100*(1-a/direct):.3f}',z)
        tests = {str(b):[ctrl,'k2','k4','k8','direct'] for b,ctrl in [(1,'v42'),(32,'v46')]}
    elif root.name=='v60':
        print('pressure adds saved_pct slots utilization_pct payload_bytes')
        for r in read(root/'out/costs.csv'):
            d,s,a,t,w,z = [int(r[k]) for k in ('direct','shared','adds','terms','width','bytes')]
            assert d==1686125 and a==s+t-321*4*64 and z==70*321*4+32*w
            print(r['pressure'],a,f'{100*(1-a/d):.3f}',w,f'{100*t/(32*w):.3f}',z)
        tests = {'1':['v42','freq','tail4','tail32']}
    else:
        assert root.name=='v61'
        dims = {r['name']:(r['rows'],r['groups']) for r in read(root.parent/'v17/out/matrices.csv')}
        mult = Counter(dims.values())
        tests = {r['matrix']:['v42','lut7','lut8'] for r in cases}
        assert len(tests)==8 and {dims[k] for k in tests}==set(mult)
        weighted = Counter()
    print('case mode CPU_ms wall_ms paired_CPU_time_ratio paired_wall_time_ratio CPU_wins wall_wins major_faults')
    assert len(cases)==sum(2*len(names)**2 for names in tests.values())
    for case,names in tests.items():
        subset = [r for r in cases if r.get('batch',r.get('matrix'))==case]
        n = len(names)
        for i in range(2*n):
            part = subset[i*n:(i+1)*n]
            assert [r['mode'] for r in part]==[names[(i+(j if i<n else n-1-j))%n] for j in range(n)]
            assert all(int(r['round'])==i and int(r['position'])==j for j,r in enumerate(part))
        for name in names:
            data = [r for r in subset if r['mode']==name]
            assert len({int(r['repeats']) for r in data})==1
            def values(k):
                scale = 1000/(64 if 'matrix' in data[0] else 1)
                return [scale*float(r[k])/int(r['repeats']) for r in data]
            times = [values(k) for k in ['busy_s','wall_s']]
            assert all(min(t)>0 for t in times)
            if name==names[0]:
                control = times
            ratios = [[a/b for a,b in zip(t,c)] for t,c in zip(times,control)]
            print(case,name,*(f'{median(t):.5f}' for t in times+ratios),
                  *(sum(x<1 for x in t) for t in ratios),sum(int(r['majflt']) for r in data))
            if root.name=='v61':
                for i,t in enumerate(times):
                    weighted[name,i]+=median(t)*mult[dims[case]]
    if root.name=='v61':
        print('shape-weighted projection estimate, ms CPU wall, excluding other model work')
        for name in names:
            print(name,*(f'{weighted[name,i]:.3f}' for i in range(2)))


if __name__=='__main__':
    report(sys.argv[1] if len(sys.argv)>1 else Path(__file__).parent)

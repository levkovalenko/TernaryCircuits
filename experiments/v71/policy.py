"""Fit on rounds 0 and 1 only. Test the frozen choices on round 2."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys

modes = ['b32F','pad2','rev4']
lengths = [3,7,8,15,16,17,31,32,33,63,64,95,104,127,128]

def fit(root):
    times=defaultdict(dict)
    with (root/'out/sweep.csv').open() as f:
        for row in csv.DictReader(f):
            m,g,n,r,p,reps=map(int,(row[k] for k in ('rows','ng','n','round','position','reps')))
            mode=row['kernel']
            assert mode==modes[(r+p)%3] and n in lengths and 0<=p<3 and 0<=r<3
            block=times[m,g,n]
            assert (r,mode) not in block and reps>0
            block[r,mode]=float(row['wall'])/reps
    assert len({k[:2] for k in times})==7 and len(times)==7*len(lengths)
    plan={}
    for key,t in sorted(times.items()):
        assert len(t)==9 and min(t.values())>0
        default='b32F' if key[2]%32==0 else 'pad2'
        def cost(name):
            return max(t[r,name]/t[r,default] for r in (0,1))
        best=min(modes,key=cost)
        plan[key]=best if cost(best)<0.97 else default
    return plan,times

def report(root):
    plan,times=fit(root)
    print('Holdout round 2. Equal weight per shape and length.')
    print('n cells b32F pad2 rev4 median_ratio_vs_b32F wins median_ratio_vs_pad2 wins')
    for n in lengths+[0]:
        keys=[k for k in plan if not n or k[-1]==n]
        choices=Counter(plan[k] for k in keys)
        scores=[]
        for control in modes[:2]:
            ratios=[times[k][2,control]/times[k][2,plan[k]] for k in keys]
            scores.extend([f'{median(ratios):.5f}',sum(x>1 for x in ratios)])
        print(n,len(keys),*(choices[c] for c in modes),*scores)

def header(root):
    plan,_=fit(root)
    lines=['static inline const char *pick71(int rows,int ng,int n){',
           '    if(n<=1 || n>128) return "b32F";']
    for (m,g,n),mode in plan.items():
        lines.append(f'    if(rows=={m} && ng=={g} && n=={n}) return "{mode}";')
    return '\n'.join(lines+['    return n%32 ? "pad2" : "b32F";','}'])+'\n'

if __name__=='__main__':
    root=Path.cwd()
    if sys.argv[1:]==['--header']:
        print(header(root),end='')
    else:
        report(root)

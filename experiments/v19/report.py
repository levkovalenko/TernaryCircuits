import csv
from pathlib import Path
from collections import Counter

if not __debug__:
    raise RuntimeError("Enable assertions")
with (Path(__file__).parent/"out"/"masks.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==9 and {(int(r['block']),r['projection']) for r in rows}=={
    (b,k) for b in (0,31,63) for k in ("gate","up","down")}
c=Counter()
for r in rows:
    c.update({k:int(v) for k,v in r.items() if k not in ("block","projection")})
n,t,h=c["dots"],c["tiles"],c["shared"]
assert n==16*t==25067520 and c["all16"]<=h<=t and c["slices"]==2592
print(dict(c))
print(f"fixed_16={c['fixed16']/n:.6%} shared={h/t:.6%} mean_palette={c['palette_sum']/c['slices']:.5f}")
for label,saved,bits in [("dynamic",0,0),("flag16",16*c["all16"],t),
                         ("shared",16*h,t*6),("stored",n,n*6)]:
    print(f"{label} popcounts={9*n-saved} saved={saved/(9*n):.6%} correction_bytes={(bits+7)//8}")
for d in (32,16,8):
    count=n*(32//d)
    print(f"width={d} repeated={count-c['dir'+str(d)]}/{count} fraction={1-c['dir'+str(d)]/count:.6%}")

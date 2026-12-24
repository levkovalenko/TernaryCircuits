import sys,csv,statistics as st
from collections import defaultdict
t=defaultdict(list)
for row in csv.DictReader(open(sys.argv[1])): t[row["method"]].append(float(row["ms"]))
for k,v in sorted(t.items(),key=lambda z:st.median(z[1])):
 print(f'{k:20} {len(v):3}',*[round(w,4) for w in st.quantiles(v,n=4)])

from experiment import root,read,weights,np
data=read(root/'out/metrics.csv')
assert len(data)==401 and {r['name'] for r in data}==weights.keys()
def mass(name):
    w=weights[name]
    return int(w['rows'])*int(w['groups'])
keys=['input','block','rows32','rows128','rows256','oracle']
for r in data:
    assert all(0<=float(r['oracle'])<=float(r[k])+1e-8 for k in keys)
print('family',' '.join(keys))
for name in ['all',*sorted({k.split('.')[-2] for k in weights})]:
    part=[r for r in data if name=='all' or name==r['name'].split('.')[-2]]
    print(name,*(f"{np.sqrt(np.average([float(r[k]) for r in part],weights=[mass(r['name']) for r in part])):.6f}" for k in keys))
for k in keys[1:]:
    print(k,'better than input',sum(float(r[k])<float(r['input']) for r in data))

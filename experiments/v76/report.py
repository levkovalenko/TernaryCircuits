from experiment import root,read,weights,np

rows=read(root/'out/matches.csv')
assert len(rows)==3*len(weights) and {r['name'] for r in rows}==weights.keys()
def mass(name):
    w=weights[name]
    return int(w['rows'])*int(w['groups'])

print('lag vectors blocks rays covered fraction_of_weight_reads')
for lag in (1,16,63):
    data=[r for r in rows if int(r['history'])==lag]
    assert len({r['name'] for r in data})==len(data)==401
    for r in data:
        assert int(r['rays'])>=4*int(r['covered'])>=4*int(r['blocks'])
        assert int(r['blocks'])>=int(r['vectors'])*int(weights[r['name']]['groups'])
    fraction=sum(int(r['blocks'])*int(weights[r['name']]['rows']) for r in data)/(63*sum(map(mass,weights)))
    print(lag,*(sum(int(r[k]) for r in data) for k in ('vectors','blocks','rays','covered')),f'{fraction:.9f}')
print('any hit',sorted({r['name'] for r in rows if int(r['rays'])}))
data=read(root/'out/errors.csv')
assert len(data)==401 and {r['name'] for r in data}==weights.keys()
for r in data:
    assert float(r['x_span'])<=float(r['x_best'])+1e-10<=float(r['x_prev'])+2e-10
    for tag in ('span','zero'):
        assert 0<=float(r[f'x_{tag}8'])<=float(r[f'x_{tag}4'])<=float(r[f'x_{tag}2'])
def score(group,label):
    values=[float(r[label]) for r in group]
    assert min(values)>=0 and np.isfinite(values).all()
    return np.sqrt(np.average(values,weights=[mass(r['name']) for r in group]))
keys=('prev','best','span','span8','zero8','span4','zero4','span2','zero2')
print('metric family',*keys)
for axis in ('x','y'):
    for fam in ['all',*sorted({name.split('.')[-2] for name in weights})]:
        group=[r for r in data if fam=='all' or r['name'].split('.')[-2]==fam]
        print(axis,fam,*(f'{score(group,axis+"_"+key):.6f}' for key in keys))
for k in (8,4,2):
    print('skip 1/'+str(k),'better than zero',sum(float(r[f'y_span{k}'])<float(r[f'y_zero{k}']) for r in data),
          'error <=1%',sum(float(r[f'y_span{k}'])<=1e-4 for r in data),
          'error <=5%',sum(float(r[f'y_span{k}'])<=.0025 for r in data))

"""Audit every call, route and logit vector against the V58 control."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
root = Path(__file__).resolve().parent
cache,out = root/'cache',root/'out'
sys.path.insert(0,str(root.parent))
from v45.report import phase,read,write

control = root.parent/'v58/out'
configs = {'v46':(5,30),'lut8':(6,34),'lut7':(4,30)}
weights = read(root.parent/'v17/out/matrices.csv')
refs = [r for r in read(control/'checks.csv') if r['version']=='v46']
ids = list(map(int,(control/'continuation.ids').read_text().splitlines()))


def layout(name,route,width,expected):
    log = (cache/f'{name}.log').read_text()
    actual = [line.split('PACK39,')[1].split(',') for line in log.splitlines() if 'PACK39,' in line]
    assert len(actual)==401 and sorted(actual)==sorted(expected)
    assert log.count('TC39 calls=401')==90 and 'DIFF,' not in log
    peaks = [int(s.split(',')[2]) for s in log.splitlines() if s.startswith('RSS,')]
    assert len(peaks)==5
    load = next(s.split(',')[1] for s in log.splitlines() if s.startswith('LOAD,'))
    assert (cache/f'{name}.ids').read_bytes()==(control/'prompt.ids').read_bytes()
    return load,max(peaks)


def report(collect,progress):
    phases,checks,meta = [],[],[]
    core = None
    if not collect and not progress:
        saved = read(out/'checks.csv')
        metadata = read(out/'layout.csv')
    for index,(name,(route,width)) in enumerate(configs.items()):
        path = out/f'{name}.csv'
        if progress and not path.exists():
            continue
        rows = read(path)
        if progress and len(rows)<3:
            continue
        core = core or rows[0]['core']
        assert all(r['mode']==name and r['core']==core for r in rows)
        assert [(r['run'],r['count']) for r in rows[:2]]==[('-1','16'),('-1','1')]
        rows = rows[2:]
        if not progress:
            assert len(rows)==len(refs)==88
            expected = [[r['name'],str(route),str(int(r['groups'])*int(r['rows'])*width)] for r in weights]
            if collect:
                load,peak = layout(name,route,width,expected)
            else:
                load,peak = metadata[index]['load_s'],int(metadata[index]['peak_kib'])
            meta.append(dict(mode=name,route=route,weight_bytes=sum(int(z) for _,_,z in expected),load_s=load,
                             peak_kib=peak,prompt_sha256=sha256((control/'prompt.ids').read_bytes()).hexdigest()))
        for i,r in enumerate(rows):
            target = refs[i]
            pos,run = int(target['pos']),int(target['run'])
            assert (r['run'],r['pos'],r['top'])==(target['run'],target['pos'],target['top'])
            assert int(r['count'])==(128 if pos<7 else 104 if pos==7 else 1)
            assert int(r['input'])==(-1 if pos<8 else ids[pos-8])
            if collect or progress:
                data = (cache/f'{name}-{run}-{pos}.bin').read_bytes()
                assert len(data)==248320*4
                digest = sha256(data).hexdigest()
            else:
                digest = saved[len(checks)]['sha256']
            assert digest==target['sha256'], (name,run,pos)
            checks.append(dict(mode=name,run=run,pos=pos,top=r['top'],sha256=digest))
            if pos==7:
                phases.append(phase(name,0,'prefill',rows[:8]))
            if pos==23:
                phases.append(phase(name,run,'decode',rows[i-15:i+1]))
        if progress:
            print(name,len(rows),'vectors verified',sum(int(r['count']) for r in rows[:8]),'prompt tokens')
    for label in ('prefill','decode'):
        print(label,'CPU and wall tokens/s, median [min,max], ratio to fresh v46')
        base = {}
        for name in configs:
            data = [r for r in phases if r['version']==name and r['phase']==label]
            if not data:
                continue
            for k in ('active_tps','wall_tps'):
                rates = [r[k] for r in data]
                m = median(rates)
                ratio = m/base.setdefault(k,m)
                print(f'{name} {k} {m:.5f} [{min(rates):.5f},{max(rates):.5f}] {ratio:.5f}x')
            print('median seconds',*(f'{k}={median(r[k] for r in data):.3f}' for k in ('busy','wall','steal')),
                  'total major faults',sum(r['majflt'] for r in data))
    if progress:
        return
    assert len(phases)==18 and len(checks)==264
    for filename,records in [('layout',meta),('checks',checks),('phases',phases)]:
        path = out/f'{filename}.csv'
        if collect:
            write(path,records)
        else:
            assert read(path)==[{k:str(v) for k,v in row.items()} for row in records]
    print('264 full logit vectors identical to V58 v46')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument('--collect',action='store_true')
    flags.add_argument('--progress',action='store_true')
    args=cli.parse_args()
    report(args.collect,args.progress)

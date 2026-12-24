"""Recompute rates from synchronized calls and compare outputs at matching positions."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import argparse
import sys

root = Path(__file__).resolve().parent
cache = root / 'cache'
out = root / 'out'
sys.path.insert(0, str(root.parent))
from v25.report import read, write

# route, bytes per 128 weights, tokens per tile
variants = {'v42': (5, 30, 16), 'v39': (4, 28, 16), 'v25': (1, 34, 4)}
clocks = ('busy', 'wall', 'steal', 'idle', 'irq', 'queue', 'process', 'cpu')


def validate_layout(name, log):
    route, width, _ = variants[name]
    rows = read(root.parent / 'v17/out/matrices.csv')
    expected = [(r['name'], str(route), str(int(r['rows'])*int(r['groups'])*width)) for r in rows]
    actual = [tuple(s.split('PACK39,')[1].split(',')) for s in log.splitlines() if 'PACK39,' in s]
    assert len(actual) == 401 and sorted(actual) == sorted(expected)
    return sum(int(size) for _, _, size in actual)


def phase(name, run, label, rows):
    counts = sum(int(r['count']) for r in rows)
    d = {k: round(sum(float(r[k]) for r in rows), 9) for k in clocks}
    assert d['wall'] > 0 and d['busy'] > 0
    return dict(version=name, run=run, phase=label, tokens=counts,
                active_tps=counts/d['busy'], wall_tps=counts/d['wall'],
                majflt=sum(int(r['majflt']) for r in rows), **d)


def show(data, name):
    print(name, 'median [min, max]')
    for label in ('prefill','decode'):
        part = [r for r in data if r['version']==name and r['phase']==label]
        if not part:
            continue
        for key in ('active_tps', 'wall_tps', 'busy', 'wall', 'steal'):
            values = [r[key] for r in part]
            print(label, key, f'{median(values):.4f} [{min(values):.4f}, {max(values):.4f}]')
        print(label, 'major faults', sum(r['majflt'] for r in part))
    for label in ('busy','wall'):
        seconds = [sum(r[label] for r in data if r['version']==name and r['run']==i)
                   for i in sorted({r['run'] for r in data if r['version']==name})]
        if seconds:
            print('scenario', label, f'{median(seconds):.4f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect',action='store_true',help='validate raw dumps and save summaries')
    parser.add_argument('--progress',action='store_true',help='check completed calls during a run')
    args=parser.parse_args()
    live = args.collect or args.progress
    assert not (args.collect and args.progress)
    phases, checks, layout, chunks, tails = [], [], [], [], []
    digests, tops = {}, {}
    prompt = None
    if not live:
        saved = read(out/'checks.csv')
        metadata = read(out/'layout.csv')
        prompt = (out/'prompt.ids').read_bytes()
    core = None
    for name in variants:
        if args.progress and not (cache/f'{name}.ids').exists():
            continue
        rows = read(out/f'{name}.csv')
        if args.progress and len(rows)<2:
            continue
        if core is None:
            core = rows[0]['core']
        assert all(r['mode']=='auto40' and r['core']==core for r in rows)
        assert [(r['run'],r['pos'],r['count']) for r in rows[:2]] == [('-1','0','16'),('-1','1','1')]
        rows = rows[2:]
        if not args.progress:
            assert len(rows)==3*24
        route, width, block = variants[name]
        if live:
            ids = (cache/f'{name}.ids').read_bytes()
            if prompt is None:
                prompt = ids
            assert ids == prompt
            log = (cache/f'{name}.log').read_text()
            size = validate_layout(name, log)
            peaks = [int(s.split(',')[-1]) for s in log.splitlines() if s.startswith('PEAK_KIB,')]
            if not args.progress:
                assert log.count('TC39 calls=401') == 74 and len(peaks)==3
            rss = max(peaks,default=0)
        else:
            size = sum(int(r['rows'])*int(r['groups'])*width for r in read(root.parent/'v17/out/matrices.csv'))
            rss = int(metadata[len(layout)]['peak_kib'])
        tokens = [int(s) for s in prompt.splitlines()]
        assert len(tokens)==1024 and all(0<=t<248320 for t in tokens)
        layout.append(dict(version=name,route=route,block=block,weight_bytes=size,
                           peak_kib=rss,prompt_sha256=sha256(prompt).hexdigest()))
        print(name, 'core',core,'weight bytes',size,'peak KiB',rss,'calls',len(rows))
        for i,r in enumerate(rows):
            run,pos = divmod(i,24)
            assert int(r['run'])==run and int(r['pos'])==pos
            assert int(r['count'])==(128 if pos<8 else 1)
            assert int(r['input'])==(-1 if pos<8 else int(rows[i-1]['top']))
            top = int(r['top'])
            assert 0<=top<248320
            if pos>=8:
                # The model's five EOG ids, printed during GGUF loading.
                assert int(r['input']) not in {248044,248046,248063,248064,248065}, (name,run,pos)
            assert tops.setdefault(pos,top)==top
            if live:
                b = (cache/f'{name}-{run}-{pos}.bin').read_bytes()
                assert len(b)==248320*4
                if args.collect:
                    logits = memoryview(b).cast('f')
                    assert logits[top] == max(logits)
                digest = sha256(b).hexdigest()
            else:
                digest = saved[len(checks)]['sha256']
            assert len(digest)==64 and digests.setdefault(pos,digest)==digest, (name,run,pos)
            checks.append(dict(version=name,run=run,pos=pos,top=top,sha256=digest))
            if pos<8:
                chunks.append(phase(name,run,str(128*(pos+1)),[r]))
            if pos==23:
                phases.append(phase(name,run,'prefill',rows[i-23:i-15]))
                phases.append(phase(name,run,'decode',rows[i-15:i+1]))
                tails.append(phase(name,run,'decode_2_to_16',rows[i-14:i+1]))
        show(phases,name)
        tail = [r for r in tails if r['version']==name]
        if tail:
            print('decode excluding first step, median CPU/wall tps',
                  *(round(median(r[k] for r in tail),4) for k in ('active_tps','wall_tps')),
                  'major faults',sum(r['majflt'] for r in tail))
        for label in ('busy','wall'):
            part=[r for r in chunks if r['version']==name]
            counts=sorted({int(r['phase']) for r in part})
            speeds=[round(median(128/r[label] for r in part if r['phase']==str(n)),3) for n in counts]
            print('chunk median tps',label,speeds)
    print('full logit vectors',len(checks),'distinct positions',len(digests))
    if args.progress:
        return
    assert len(checks)==216 and len(digests)==24
    for filename,data in [('layout',layout),('checks',checks),('phases',phases),('chunks',chunks),('tails',tails)]:
        path=out/f'{filename}.csv'
        if args.collect:
            write(path,data)
        else:
            assert read(path)==[{k:str(v) for k,v in row.items()} for row in data]
    if args.collect:
        for name in variants:
            for run in range(3):
                assert (cache/f'{name}-{run}.txt').read_bytes()==(cache/'v42-0.txt').read_bytes()
        (out/'prompt.ids').write_bytes(prompt)
        (out/'prompt.txt').write_bytes((cache/'v42.txt').read_bytes())
        (out/'greedy.txt').write_bytes((cache/'v42-0.txt').read_bytes())


if __name__=='__main__':
    main()

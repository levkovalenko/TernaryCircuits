"""One fixed follow-up token per prefix, verified across kernels and repeats."""
from pathlib import Path
from statistics import median
import csv,sys,hashlib
root=Path(__file__).resolve().parent
cache=root/"cache"
out=root/"out"
sys.path.insert(0,str(root.parent))
from v25.report import read,write
lengths=[8,16,32,64,128]
def check(collect):
    checks=[]
    saved={} if collect else {(r['label'],int(r['run']),int(r['pos'])):r['sha256'] for r in read(out/'checks.csv')}
    ref={}
    print('kernel prefix prefill_CPU decode_CPU prefill_wall decode_wall prefill_major decode_major')
    for mode in ('hybrid39','block'):
        raw=read(out/f'{mode}.csv')
        assert len(raw)==32 and len({r['core'] for r in raw})==1
        assert [(r["run"],r["count"]) for r in raw[:2]]==[("-1","5"),("-1","1")]
        if collect:
            log=(cache/f'{mode}.log').read_text()
            assert log.count('TC39 calls=401')==32
            assert log.count('PACK39,')==401
            for line in log.splitlines():
                if 'PACK39,' in line:
                    assert int(line.split('PACK39,')[1].split(',')[1])==(4 if mode=='hybrid39' else 1)
        rates={(n,j):[] for n in lengths for j in range(2)}
        for i in range(15):
            n=lengths[(i+2*(i//5))%5]
            for j in range(2):
                r=raw[2+2*i+j]
                assert (int(r['run']),int(r['pos']),int(r['count']),int(r['input']))==(i,j,n if j==0 else 1,-1 if j==0 else 11751)
                if collect:
                    b=(cache/f'{mode}-{i}-{j}.bin').read_bytes()
                    assert len(b)==248320*4
                    h=hashlib.sha256(b).hexdigest()
                else: h=saved[mode,i,j]
                assert ref.setdefault((n,j),(h,r['top']))==(h,r['top'])
                checks.append(dict(label=mode,run=str(i),prefix=str(n),pos=str(j),sha256=h))
                rates[n,j].append(r)
        for n in lengths:
            vals=[median(int(r['count'])/float(r[k]) for r in rates[n,j]) for k in ('busy','wall') for j in range(2)]
            print(mode,n,*(f'{v:.4f}' for v in vals),*(sum(int(r['majflt']) for r in rates[n,j]) for j in range(2)))
    assert len(ref)==10 and len(checks)==60
    if collect: write(out/'checks.csv',checks)
    else: assert checks==read(out/'checks.csv')
    print("60 full logit vectors agree by prefix and position")
if __name__=="__main__": check('--collect' in sys.argv)

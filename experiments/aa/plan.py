"""Generate two balanced A/A rounds per prompt. Positive controls repeat B work."""
from random import Random
old=['ru','en','code','legacy','fresh']
new=['river','museum','sql','article']
short=old[:3]+new[:3]
long=old[3:]+new[3:]
def plan():
    rng=Random(20261225)
    for suite,keys in [('cal',old),('test',new),('positive',new[:3])]:
        order={k:rng.randrange(2) for k in keys}
        for rep in range(2 if suite!='positive' else 1):
            cases=keys.copy()
            rng.shuffle(cases)
            for i,k in enumerate(cases):
                rev=order[k]^rep if suite!='positive' else i%2
                n=64 if k in short else 1000
                for arm in ('BA' if rev else 'AB'):
                    for copy in range(1+int(suite=='positive' and arm=='B')):
                        yield suite,k,n,rep,arm,copy
if __name__=='__main__':
    for i,rec in enumerate(plan()): print(i,*rec)

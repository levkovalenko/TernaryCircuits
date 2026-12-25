"""Weight reads and padded lanes per full projection. No DRAM timing model."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parent
with (root.parent/'v17/out/matrices.csv').open() as source:
    sizes = {r['name']: 30*int(r['rows'])*int(r['groups']) for r in csv.DictReader(source)}
last = {'output.weight', *(f'blk.63.ffn_{p}.weight' for p in ('down', 'gate', 'up'))}
assert len(sizes) == 401 and last <= sizes.keys()
single = sum(sizes[m] for m in last)
full = sum(sizes.values()) - single


def account(n):
    passes = [0, 0, 0]
    extra = [0, 0]
    chunks = (n+127)//128
    for start in range(0, n, 128):
        b = min(128, n-start)
        passes[0] += b//32 + (b%32)//16 + b%16
        passes[1] += (b+31)//32
        passes[2] += 1
        if b > 1:
            extra[0] += -b % 2
            extra[1] += -b % 4
    assert passes[0] >= passes[1] >= passes[2] == chunks
    return [p*full + chunks*single for p in passes] + extra


assert account(31) == [90584064000, 5999616000, 5999616000, 1, 1]
assert account(32) == [5999616000]*3 + [0, 0]
assert account(1000)[:3:2] == [222804787200, 47996928000]
print('tokens,v46_bytes,pad2_bytes,tensor_bytes,pad2_extra,tensor_extra')
for n in [*range(1,129), 1000]:
    print(n, *account(n), sep=',')

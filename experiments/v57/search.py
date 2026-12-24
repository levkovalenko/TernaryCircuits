"""Enumerate exact 16-bit SIMD decoders for pairs of four-trit codes."""
from math import ceil
from pathlib import Path
import re
import subprocess
import numpy as np


def solutions():
    a,b = np.indices((81,81),dtype=np.int64)
    for s in range(81,102):
        x = a+s*b
        assert x.max()<8192
        for shift in range(7):
            m = ceil((1<<(16+shift))/s)
            q = (x*m)>>(16+shift)
            if np.array_equal(q,b):
                assert m<65536 and np.array_equal(x+q*(256-s),a+256*b)
                yield s,m,shift
                break


def body(s,m,shift):
    quot = f'_mm512_mulhi_epu16(x,_mm512_set1_epi16({m}))'
    if shift:
        quot = f'_mm512_srli_epi16({quot},{shift})'
    return f'''    auto b={quot};
    return _mm512_add_epi16(x,_mm512_mullo_epi16(b,_mm512_set1_epi16({256-s})));'''


def inspect():
    options = list(solutions())
    assert len(options)==21
    code = ['#include <immintrin.h>']
    for s,m,shift in options:
        code.append(f'extern "C" __m512i pair_{s}(__m512i x){{\n{body(s,m,shift)}\n}}')
    path = Path('cache/candidates.cpp')
    path.parent.mkdir(exist_ok=True)
    path.write_text('\n'.join(code))
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-c',path,'-o','cache/candidates.o'],check=True)
    asm = subprocess.check_output(['objdump','-d','--no-show-raw-insn','cache/candidates.o'],text=True)
    print('stride multiplier shift correction maxcode vector_ops instructions')
    ranked = []
    for s,m,shift in options:
        section = asm.split(f'<pair_{s}>:\n')[1].split('ret')[0]
        ops = re.findall(r'^\s*[0-9a-f]+:\s+(v\w+)',section,re.M)
        assert 'vpmulhuw' in ops
        count = sum(not op.startswith(('vpbroadcast','vmov')) for op in ops)
        print(s,m,shift,256-s,80+s*80,count,','.join(ops))
        ranked.append((count,len(ops),shift,s,m))
    _,_,shift,s,m = min(ranked)
    print('selected',s,m,shift)


if __name__=='__main__':
    inspect()

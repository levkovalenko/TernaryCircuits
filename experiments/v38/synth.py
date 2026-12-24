"""Generate a joint parity/carry circuit across all canonical ternary triples."""
from itertools import product
from pathlib import Path
import sys
def digits(t):
    return tuple((t//3**i)%3-1 for i in range(3))
def build():
    funcs={0:'zero',255:'ones',240:'x',204:'y',170:'z'}
    gates=[]
    def wire(code):
        if code not in funcs and 255-code in funcs: return '-'+funcs[255-code]
        if code not in funcs:
            funcs[code]=f'g{len(gates)}'
            gates.append(code)
        return funcs[code]
    rows=[]
    for t in range(14,27):
        w=digits(t)
        parity=carry=0
        for i,bits in enumerate(product((0,1),repeat=3)):
            total=sum(x if sign>0 else 1-x for x,sign in zip(bits,w) if sign)
            parity|=(total&1)<<i
            carry|=(total>>1)<<i
        rows.append((t,wire(parity),wire(carry),w.count(-1)))
    return gates,rows
def emit():
    gates,rows=build()
    print('static inline void circuit38(int16_t (*dst)[32],__m512i x,__m512i y,__m512i z){')
    print('    const auto zero=_mm512_setzero_si512();')
    for j,c in enumerate(gates):
        print(f'    auto g{j}=_mm512_ternarylogic_epi32(x,y,z,{c});')
    print('    _mm512_store_si512(dst[13],zero);')
    for t,p,c,n in rows:
        op='sub' if p.startswith('-') else 'add'
        assert not c.startswith('-')
        print(f'    auto v{t}=_mm512_add_epi16(_mm512_{op}_epi16(_mm512_slli_epi16({c},1),{p.lstrip("-")}),_mm512_set1_epi16({n-int(op=="sub")}));')
        print(f'    _mm512_store_si512(dst[{t}],v{t});')
        print(f'    _mm512_store_si512(dst[{26-t}],_mm512_sub_epi16(zero,v{t}));')
    print('}')
def check():
    gates,rows=build()
    codes=[0,255,240,204,170]
    wires=dict(zip(('zero','ones','x','y','z'),codes))
    wires.update({f'g{i}':c for i,c in enumerate(gates)})
    wires.update({"-"+k:255-v for k,v in wires.items()})
    outputs=[wires[v] for _,p,c,_ in rows for v in (p,c) if wires[v] not in codes]
    assert len({min(i,255-i) for i in outputs})==len(gates)
    for t,p,c,n in rows:
        for i,vals in enumerate(product((0,1),repeat=3)):
            assert ((wires[p]>>i)&1)+2*((wires[c]>>i)&1)==n+sum(a*b for a,b in zip(digits(t),vals))
    print("nontrivial outputs",len(outputs),"unique LUT3",len(gates),"up to complement",
          len({min(i,255-i) for i in outputs if (255-i) not in codes}))
    print("LUT3 immediates",gates)
    print("address parity carry bias")
    for row in rows: print(*row)
if __name__=="__main__":
    if "--emit" in sys.argv: emit()
    else: check()

"""Generate x86-64 System V straight-line assembly. One XMM = 16 octets."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v28"))
from logic import weights,idx


def opcode(op,args):
    result=0
    for i in range(8):
        x,y,z=[((i>>(2-j))&1) ^ (v<0) for j,v in enumerate(args)]
        v={"mux":y if x else z,"and":x&y,"xor":x^y,
           "step":x^(y&(1-z)),"par":x^y^z,"maj":int(x+y+z>=2)}[op]
        result|=v<<i
    return result


def emit(n):
    path=Path(__file__).resolve().parents[1]/f"v{n}/cache/net"
    with path.open() as f:
        count,symbols=map(int,f.readline().split())
        assert symbols==3281
        print(f'extern "C" void plan{n}(uint8_t *);')
        print('asm(R"asm(\n.pushsection .text\n.p2align 6')
        print(f'.hidden plan{n}\n.type plan{n},@function\nplan{n}:')
        for u in range(9,9+count):
            op,*args=f.readline().split()
            args=list(map(int,args))
            a,b,c=map(idx,args)
            assert max(a,b,c)<u
            imm=opcode(op,args)
            print(f'vmovdqa {16*a}(%rdi), %xmm0')
            print(f'vmovdqa {16*b}(%rdi), %xmm1')
            print(f'vpternlogd ${imm}, {16*c}(%rdi), %xmm1, %xmm0')
            print(f'vmovdqa %xmm0, {16*u}(%rdi)')
        print(f'ret\n.size plan{n},.-plan{n}\n.popsection\n)asm");')
        print(f'static constexpr int nodes{n}={count+9};')
        print(f'static constexpr int16_t output{n}[3281][5]={{')
        for t in range(symbols):
            roots=list(map(int,f.readline().split()))
            assert len(roots)==4 and max(map(idx,roots))<count+9<32768
            print('{'+','.join(map(str,[*roots,weights(t).count(-1)]))+'},')
        print('};')
        assert not f.read()

if __name__=="__main__":
    for n in sys.argv[1:]:
        assert n in ("28","29","30","31")
        emit(n)

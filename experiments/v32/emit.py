"""Generate V31 opcodes with last-use recycling and immediate 16-output drains."""
from collections import Counter
import sys
from pathlib import Path
from schedule import read_net, schedule, idx, weights

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v31"))
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location("emit31",Path(sys.path[0])/"emit.py")
emit31=module_from_spec(spec)
spec.loader.exec_module(emit31)
opcode=emit31.opcode


def generate():
    gates,rows=read_net()
    events=schedule(gates,rows,"address")
    # Keep outputs through the end of one transpose tile.
    blocks=[[] for _ in range(206)]
    address=0
    for u in events:
        if u>=0:
            blocks[address//16].append(u)
        else:
            assert address==~u
            address+=1
    count=Counter(idx(a) for op,args in gates.values() for a in args)
    count.update(idx(a) for row in rows for a in row)
    loc={i:i for i in range(9)}
    free=[]
    size=9
    def release(args):
        for a in args:
            i=idx(a)
            count[i]-=1
            if count[i]==0 and i>=9:
                free.append(loc.pop(i))
    remap=[]
    for j,block in enumerate(blocks):
        print(f'extern "C" void chunk{j}(uint8_t *);')
        print('asm(R"asm(\n.pushsection .text\n.p2align 4')
        print(f'.hidden chunk{j}\n.type chunk{j},@function\nchunk{j}:')
        for u in block:
            op,args=gates[u]
            a,b,c=[16*loc[idx(v)] for v in args]
            release(args)
            if not free:
                free.append(size)
                size+=1
            loc[u]=free.pop()
            print(f'vmovdqa {a}(%rdi), %xmm0')
            print(f'vmovdqa {b}(%rdi), %xmm1')
            print(f'vpternlogd ${opcode(op,args)}, {c}(%rdi), %xmm1, %xmm0')
            print(f'vmovdqa %xmm0, {16*loc[u]}(%rdi)')
        print(f'ret\n.size chunk{j},.-chunk{j}\n.popsection\n)asm");')
        for t in range(16*j,min(16*j+16,len(rows))):
            remap.append([loc[v] if v>=0 else ~loc[~v] for v in rows[t]]+[weights(t).count(-1)])
            release(rows[t])
    assert len(loc)==9 and len(remap)==3281 and not any(count.values())
    print('static void (*const chunks[])(uint8_t *)={'+','.join(f'chunk{i}' for i in range(len(blocks)))+'};')
    print(f'static constexpr int slots32={size};')
    print('static constexpr int16_t mapped32[3281][5]={')
    for row in remap:
        print('{'+','.join(map(str,row))+'},')
    print('};')

if __name__=="__main__":
    generate()

"""Prove the local dependency closure and count array payloads, not cache traffic."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from v25.report import read, write

OUT=Path(__file__).resolve().parent/"out"
F,D,H=17408,5120,1024
PLANS=("full","glu","pack","stream")
COUNTS=(1,104,128)


def closure():
    mask=[1<<i for i in range(H)]
    stage=[]
    for j in range(10):
        d=1<<j
        prev=mask
        mask=[a|prev[i^d] for i,a in enumerate(prev)]
        assert all(v.bit_count()==2*d for v in mask)
        stage.append(dict(stage=j+1,span=2*d,dependencies=mask[0].bit_count()))
    assert set(mask)=={2**H-1}
    blocks=[]
    for tile in range(F//H):
        first=tile*H
        assert first%128==first%32==0
        # A Q8 scale uses exactly the 32 outputs in one subgroup.
        for off in range(0,H,32):
            assert all(v==(1<<H)-1 for v in mask[off:off+32])
        blocks.append(dict(tile=tile,first_row=first,end_exclusive=first+H,
                           first_q8=first//32,q8_blocks=H//32,
                           first_down_group=first//128,down_groups=H//128))
    assert [r["first_down_group"]+j for r in blocks for j in range(r["down_groups"])]==list(range(F//128))
    return stage,blocks


def payload(n,mode):
    # Peak local array payload by stage. No external input, final destination,
    # debug copies, persistent weights or stack/register temporaries.
    b=n if n!=104 else 32
    z=4*n*F
    tile=4*b*H
    qin=34*n*(D//32)
    qout=34*b*(F//32)
    qtile=34*b*(H//32)
    passes=4 if n==104 else 1
    weights=3*D*F//128*30
    rev=n==128
    # Active extent of V67 transformed inputs plus one accumulator stripe.
    # Other kernels operate on a single group at a time.
    gate_scratch=((D//128)*160+512*4)*b if rev else 160*b if n>1 else 32
    down_scratch=((F//128)*160+512*4)*b if rev else gate_scratch
    if mode=="full":
        gate=2*z+34*b*(D//32)+gate_scratch
        combine=3*z
        rotate=2*z
        reduce=z+qout+down_scratch
    elif mode=="glu":
        gate=qin+2*tile+gate_scratch+z
        combine=qin+2*tile+z
        rotate=2*z
        reduce=z+qout+down_scratch
    else:
        buffered=mode=="pack"
        keep=qout if buffered else qtile
        # Conservative capacity for the active stages, including all Q8 slots
        # held by PACK. Prepared inputs in scratch66 survive across tiles.
        gate=qin+2*tile+gate_scratch+(qout if buffered else 0)
        combine=qin+2*tile+(qout if buffered else 0)+(160*b*(D//128) if rev else 0)
        rotate=qin+2*tile+keep+(160*b*(D//128) if rev else 0)
        if buffered:
            reduce=qout+down_scratch+(qin if n>b else 0)
        else:
            stream_scratch=gate_scratch+(160*b*(H//128) if rev else 0)
            reduce=qin+qtile+stream_scratch
    # In rev4 the fragmented down projection spills 16 partial vectors and
    # reads them back. In b32F/pad2/single each group already updates y.
    extra_io=2*(F//H-1)*D*4*n if mode=="stream" and rev else 0
    return dict(n=n,plan=mode,lanes=b,weights=weights,passes=passes,weight_reads=weights*passes,
                gate_bytes=gate,combine_bytes=combine,rotation_bytes=rotate,down_bytes=reduce,
                peak_bytes=max(gate,combine,rotate,reduce),output_bytes=n*D*4,
                q8_input_vectors=n*(2 if mode=="full" else 1),q8_down_groups=n*F//32,
                down_slices=17 if mode=="stream" else 1,extra_down_rw=extra_io,
                full_width_stages={"full":5,"glu":3,"pack":0,"stream":0}[mode],
                extra_tensor_copies=0)


def verify(collect=False):
    stage,blocks=closure()
    sizes=[payload(n,m) for n in COUNTS for m in PLANS]
    for name,rows in [("stages",stage),("blocks",blocks),("memory",sizes)]:
        path=OUT/(name+".csv")
        if collect:
            write(path,rows)
        assert read(path)==[{k:str(v) for k,v in row.items()} for row in rows]
    print("10 FWHT stages, 17 blocks, 136 sequential down groups, 12 payload estimates")


if __name__=="__main__":
    verify("--collect" in sys.argv)

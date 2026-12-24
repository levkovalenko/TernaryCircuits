"""Decode-only three-way build. Route 4, 5 or 6 is fixed at model load."""
from pathlib import Path
import subprocess
import sys
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'
subprocess.run([sys.executable,here/'configure.py',tree],check=True)
exec_patch={
    'dispatch.hpp':[('r==JOINT43||r<=BLOCK25?34:28','r==JOINT43?30:r<=BLOCK25?34:28')],
    'run44.hpp':[('static_cast<Joint43 *>(dest)','static_cast<Seven42 *>(dest)'),('encode43(t,j,u)','encode42(t,j,u)')],
}
for filename,patches in exec_patch.items():
    p=dst/filename
    s=p.read_text()
    for before,after in patches:
        assert s.count(before)==1
        s=s.replace(before,after)
    p.write_text(s)
p=dst/'apply.hpp'
s=p.read_text()
a=s.index('        GGML_ASSERT(route==')
b=s.index('        b+=n;',a)
p.write_text(s[:a]+'''        GGML_ASSERT(x->ne[1]==1 && x->ne[2]==1 && params->wsize>=4*ng*sizeof(*q));
        GGML_ASSERT(route==HYBRID39 || route==SEVEN42 || route==JOINT43);
        int n=1,nt=rows/16;
        quant(static_cast<const float *>(x->data),q,x->ne[0]);
        float *y=static_cast<float *>(op->data);
        std::fill_n(y,rows,0.f);
        for(int g=0;g<ng;g++){
            auto a=q+4*g;
            if(route==HYBRID39) hybrid39<1>(static_cast<const Hybrid39 *>(w->data)+g*nt,nt,a,4*ng,&y);
            else if(route==SEVEN42) pair49<1>(static_cast<const Pair49 *>(w->data)+g*nt,nt,a,4*ng,&y);
            else seven42<1>(static_cast<const Seven42 *>(w->data)+g*nt,nt,a,4*ng,&y);
        }
'''+s[b:])

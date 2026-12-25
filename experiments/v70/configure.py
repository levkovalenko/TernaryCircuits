"""Pad only private linear-kernel buffers. Attention and state still see n tokens."""
from pathlib import Path
import subprocess
import sys
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'
subprocess.run([sys.executable,here.parent/'v68/configure.py',tree],check=True)
p=dst/'tc17.hpp'
s=p.read_text()
a='size=ggml_row_size(GGML_TYPE_Q8_0,ggml_nelements(op->src[1]));'
assert s.count(a)==1
p.write_text(s.replace(a,a+'''
        size+=3*ggml_row_size(GGML_TYPE_Q8_0,op->src[1]->ne[0]);'''))
p=dst/'apply.hpp'
s=p.read_text()
a=s.index('        bool tensor=')
b=s.index('        float *y[128]',a)
s=s[:a]+'''        bool tensor=!strcmp(name,"rev4") && x->ne[1]>1 && x->ne[1]<=128;
        bool pad2=!strcmp(name,"pad2") && x->ne[1]>1 && x->ne[1]<=128;
        int n=tensor?int(x->ne[1]):pad2?std::min<int>(32,x->ne[1]-b):
            (b+32<=x->ne[1]?32:b+16<=x->ne[1]?16:1);
        int lanes=tensor?((n+3)/4)*4:pad2?((n+1)/2)*2:n;
        GGML_ASSERT(params->wsize>=lanes*ng*4*sizeof(*q));
'''+s[b:]
a=s.index('        if(tensor){')
b=s.index('        }else if(n==1){',a)
s=s[:a]+'''        if(lanes>n){
            static std::vector<float> dummy;
            dummy.resize(size_t(lanes-n)*rows);
            for(int j=n;j<lanes;j++) y[j]=dummy.data()+size_t(j-n)*rows;
            memset(q+4*n*ng,0,size_t(lanes-n)*4*ng*sizeof(*q));
        }
        if(tensor){
            tensor67<4,true,1,32>(static_cast<const Seven42 *>(w->data),rows,ng,q,y,lanes);
        }else if(pad2){
            for(int j=0;j<lanes;j++) std::fill_n(y[j],rows,0.f);
            for(int g=0;g<ng;g++)
                fused46<2>(static_cast<const Seven42 *>(w->data)+g*nt,nt,q+4*g,4*ng,y,lanes);
'''+s[b:]
p.write_text(s)

"""Install the new kernels in the same V45 scratch library as the reference."""
from pathlib import Path
import shutil
import subprocess
import sys
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'
subprocess.run([sys.executable,here.parent/'v45/configure.py',tree],check=True)
for path in [here.parent/'v46/wide.hpp',here/'single.hpp']:
    shutil.copyfile(path,dst/path.name)
(dst/'fused.hpp').write_bytes(subprocess.check_output([sys.executable,here.parent/'v46/fuse.py']))
p=dst/'apply.hpp'
s=p.read_text()
a=s.index('        GGML_ASSERT(route==BLOCK25')
b=s.index('        GGML_ASSERT(params->wsize',a)
s=s[:a]+'''        GGML_ASSERT(route==SEVEN42);
        const char *name=std::getenv("TC_KERNEL");
        GGML_ASSERT(name);
        int width=(!strcmp(name,"b32") || !strcmp(name,"b32F"))?32:16;
        int n=(b+width<=x->ne[1])?width:((b+16<=x->ne[1])?16:1);
'''+s[b:]
a=s.index('        if(n>1)')
b=s.index('        b+=n;',a)
s=s[:a]+'''        int nt=rows/16;
        if(n==1 && x->ne[1]==1 && !strcmp(name,"base")){
            route39<1>(route,w->data,rows,ng,q,y);
        }else{
            for(int j=0;j<n;j++) std::fill_n(y[j],rows,0.f);
            bool fused=!strcmp(name,"b32F");
            int id=!strcmp(name,"streamF")?1:!strcmp(name,"S12")?2:
                   !strcmp(name,"fused")?3:!strcmp(name,"F8")?4:0;
            for(int g=0;g<ng;g++){
                auto t=static_cast<const Seven42 *>(w->data)+g*nt;
                auto a=q+4*g;
                if(n==32 && fused) fused46<2>(t,nt,a,4*ng,y,n);
                else if(n==32) seven42<32>(t,nt,a,4*ng,y);
                else if(n==16) seven42<16>(t,nt,a,4*ng,y);
                else if(id==1) single47<0,true,true>(t,nt,a,y[0]);
                else if(id==2) single47<12,false,true>(t,nt,a,y[0]);
                else if(id==3) single47<0,true,false>(t,nt,a,y[0]);
                else if(id==4) single47<8,true,true>(t,nt,a,y[0]);
                else seven42<1>(t,nt,a,4*ng,y);
            }
        }
'''+s[b:]
# Use exactly one common path for every single-token tail of a prefill.
s=s.replace('x->ne[1]==1 && !strcmp(name,"base")','(!strcmp(name,"base") || !strncmp(name,"b32",3))')
p.write_text('#include "wide.hpp"\n#include "fused.hpp"\n#include "single.hpp"\n'+s.replace('float *y[16]', 'float *y[32]'))

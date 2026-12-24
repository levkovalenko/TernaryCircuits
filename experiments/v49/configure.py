"""Install a 28-byte variant of route 5 in an isolated V47 source tree."""
from pathlib import Path
import shutil
import subprocess
import sys
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'
subprocess.run([sys.executable,here.parent/'v47/configure.py',tree],check=True)
shutil.copy(here/'pair.hpp',dst)
(dst/'all49.hpp').write_bytes(subprocess.check_output([sys.executable,here/'generate.py']))
def patch(file,before,after):
    p=dst/file
    s=p.read_text()
    assert s.count(before)==1
    p.write_text(s.replace(before,after))
patch('dispatch.hpp','r==SEVEN42?30','r==SEVEN42?28')
patch('routes.hpp','#include "run44.hpp"','#include "wide.hpp"\n#include "all49.hpp"\n#include "run44.hpp"')
patch('run44.hpp','static_cast<Seven42 *>(dest)','static_cast<Pair49 *>(dest)')
patch('run44.hpp','encode42(t,j,u)','encode49(t,j,u)')
p=dst/'apply.hpp'
s=p.read_text()
a=s.index('        const char *name=')
b=s.index('        int n=',a)
s=s[:a]+'        int width=32;\n'+s[b:]
a=s.index('        if(n==1 &&')
b=s.index('        b+=n;',a)
p.write_text(s[:a]+'''        for(int j=0;j<n;j++) std::fill_n(y[j],rows,0.f);
        for(int g=0;g<ng;g++){
            auto t=static_cast<const Pair49 *>(w->data)+g*nt;
            auto a=q+4*g;
            if(n==32) prefill49<2>(t,nt,a,4*ng,y,n);
            else if(n==16) pair49<16>(t,nt,a,4*ng,y);
            else pair49<1>(t,nt,a,4*ng,y);
        }
'''+s[b:])

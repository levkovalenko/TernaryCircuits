"""Install triple-plus-trit representation for all three decode modes."""
from pathlib import Path
import subprocess
import sys
import shutil
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'
subprocess.run([sys.executable,here.parent/'v47/configure.py',tree],check=True)
p=dst/'seven.hpp'
s=p.read_text()
assert s.count('27*v[96]')==s.count('data[i]=')==1
p.write_text(s.replace('27*v[96]','32*v[96]').replace('data[i]=','data[(i%27)+32*(i/27)]='))
shutil.copy(here/'triple73.hpp',dst)
p=dst/'apply.hpp'
s=p.read_text()
a=s.index('        if(n==1 &&')
b=s.index('        }else{',a)
p.write_text('#include "triple73.hpp"\n'+s[:a]+'''        if(n==1){
            if(!strcmp(name,"b32F")){
                route39<1>(route,w->data,rows,ng,q,y);
            }else{
                bool direct=!strcmp(name,"direct");
                GGML_ASSERT(direct || !strcmp(name,"shared"));
                std::fill_n(y[0],rows,0.f);
                for(int g=0;g<ng;g++){
                    auto t=static_cast<const Seven42 *>(w->data)+g*nt;
                    if(direct) split73<true>(t,nt,q+4*g,y[0]);
                    else split73<false>(t,nt,q+4*g,y[0]);
                }
            }
'''+s[b:])

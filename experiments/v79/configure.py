from pathlib import Path
import shutil
import subprocess
import sys
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'
subprocess.run([sys.executable,here.parent/'v70/configure.py',tree],check=True)
shutil.copy(here.parent/'v71/out/pick.hpp',dst)
shutil.copy(here/'dynamic.hpp',dst)
p=dst/'tc17.hpp'
s=p.read_text()
a='pack39(t->data,static_cast<const uint8_t *>(data),m,ng,route);'
assert s.count(a)==1
p.write_text('#include <unordered_map>\n'+s.replace(a,a+'\n            prepare79(t->data,static_cast<const uint8_t *>(data),m,ng);'))
p=dst/'apply.hpp'
s=p.read_text().replace('GGML_ASSERT(name);','''GGML_ASSERT(name);
        if(!strcmp(name,"adaptive")) name=pick71(rows,ng,x->ne[1]);''')
a='            route39<1>(route,w->data,rows,ng,q,y);'
assert s.count(a)==1
p.write_text('#include "pick.hpp"\n#include "dynamic.hpp"\n'+s.replace(a,'''            if(x->ne[1]==1 && (!strcmp(name,"one") || !strcmp(name,"eighth") || !strcmp(name,"history"))){
                dynamic79(static_cast<const Seven42 *>(w->data),rows,ng,q,
                          (const float*)x->data,y[0],name,atoi(std::getenv("TC_EPOCH")));
            }else route39<1>(route,w->data,rows,ng,q,y);'''))

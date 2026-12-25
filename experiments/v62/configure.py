"""Install routes 4/6 for LUT7/LUT8, retain the V47 b32F control on route 5."""
from pathlib import Path
import shutil
import subprocess
import sys
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'
subprocess.run([sys.executable,here.parent/'v47/configure.py',tree],check=True)
for path in [here.parent/'v61/lookup.hpp',here/'prefill.hpp']:
    shutil.copy(path,dst)
def patch(file,before,after):
    p=dst/file
    s=p.read_text()
    assert s.count(before)==1
    p.write_text(s.replace(before,after))
patch('dispatch.hpp','r==SEVEN42?30','(r==SEVEN42||r==HYBRID39)?30')
patch('routes.hpp','#include "run44.hpp"','#include "run44.hpp"\n#include "prefill.hpp"')
patch('routes.hpp','    if(route>=SEVEN42) return pack44','''    if(route==HYBRID39) return pack62<true>(dest,src,rows,ng);
    if(route==JOINT43) return pack62<false>(dest,src,rows,ng);
    if(route>=SEVEN42) return pack44''')
patch('apply.hpp','GGML_ASSERT(route==SEVEN42);','GGML_ASSERT(route>=HYBRID39);')
patch('apply.hpp','        if(n==1 &&','''        if(route==HYBRID39) product62<true>(w->data,rows,ng,q,y,n);
        else if(route==JOINT43) product62<false>(w->data,rows,ng,q,y,n);
        else if(n==1 &&''')

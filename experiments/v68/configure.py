"""Install the selected kernel beside b32F without changing the model layout."""
from pathlib import Path
import shutil
import subprocess
import sys
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'
subprocess.run([sys.executable,here.parent/'v47/configure.py',tree],check=True)
shutil.copy(here.parent/'v66/tensor.hpp',dst)
(dst/'schedule.hpp').write_bytes(subprocess.check_output([sys.executable,here.parent/'v67/generate.py']))
result=subprocess.check_output([sys.executable,here.parent/'v67/select_kernel.py'],text=True)
assert result==(here.parent/'v67/out/summary.txt').read_text()
_,mode,call=result.splitlines()[-1].split()
assert (mode,call)==('rev4','tensor67<4,true,1,32>')
p=dst/'apply.hpp'
s=p.read_text()
a=s.index('        int width=')
b=s.index('        GGML_ASSERT(params->wsize',a)
s=s[:a]+'''        bool tensor=!strcmp(name,"rev4") && x->ne[1]<=128 && x->ne[1]%4==0;
        int n=tensor?int(x->ne[1]):(b+32<=x->ne[1]?32:b+16<=x->ne[1]?16:1);
'''+s[b:]
s=s.replace('float *y[32];','float *y[128];')
a=s.index('        if(n==1 &&')
b=s.index('            route39<1>',a)
s=s[:a]+'''        if(tensor){
            '''+call+'''(static_cast<const Seven42 *>(w->data),rows,ng,q,y,n);
        }else if(n==1){
'''+s[b:]
s=s.replace('bool fused=!strcmp(name,"b32F");','bool fused=true;')
p.write_text('#include "schedule.hpp"\n'+s)

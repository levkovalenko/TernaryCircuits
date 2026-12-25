"""Install V81-V83 alongside V71, in one build with one set of V42 weights."""
from pathlib import Path
import shutil
import subprocess
import sys
exp=Path(__file__).resolve().parents[1]
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'
subprocess.run([sys.executable,exp/'v79/configure.py',tree],check=True)
for path in ('v81/quartet.hpp','v82/unique.hpp','v83/energy.hpp'):
    shutil.copy(exp/path,dst)
policy=subprocess.check_output([sys.executable,exp/'v83/calibrate.py'],text=True)
assert policy==(exp/'v83/out/policy.txt').read_text()
cap=int(policy.splitlines()[-1].split()[-1])
p=dst/'apply.hpp'
s=p.read_text()
a=s.index('        bool tensor=')
b=s.index('        bool pad2=',a)
s=s[:a]+'''        bool quartet=!strcmp(name,"quartet");
        bool unique=!strcmp(name,"unique");
        bool tensor=(quartet || unique || !strcmp(name,"rev4")) && x->ne[1]>1 && x->ne[1]<=128;
'''+s[b:]
a=s.index('        if(tensor){')
b=s.index('            tensor67',a)
s=s[:a]+'''        if(tensor && unique){
            tensor82(static_cast<const Seven42 *>(w->data),rows,ng,q,y,n,lanes);
        }else if(tensor && quartet){
            tensor81(static_cast<const Seven42 *>(w->data),rows,ng,q,y,lanes);
        }else if(tensor){
'''+s[b:]
a=s.index('            if(x->ne[1]==1 &&')
s=s[:a]+'''            if(x->ne[1]==1 && !strcmp(name,"energy") && strstr(w->name,".ffn_")){
                energy83(static_cast<const Seven42 *>(w->data),rows,ng,q,y[0]);
            }else '''+s[a:].lstrip()
p.write_text(s.replace('#include "schedule.hpp"',f'''#include "schedule.hpp"
#include "quartet.hpp"
#include "unique.hpp"
static constexpr int cap83={cap};
#include "energy.hpp"'''))

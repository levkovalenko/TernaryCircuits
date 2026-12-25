"""Combine the V57 13-bit decoder with the V67 rev4 schedule."""
from pathlib import Path
import shutil
import subprocess
import sys
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'
(here.parent/'v57/cache').mkdir(exist_ok=True)
subprocess.run([sys.executable,here.parent/'v57/configure.py',tree],check=True)
shutil.copy(here.parent/'v66/tensor.hpp',dst)
pair=(dst/'pair.hpp').read_text()
assert '87*digit(1)' in pair and '_mm512_set1_epi16(754)' in pair
start=pair.index('static inline void expand49')
expand=pair[start:].replace('expand49','expand69').replace('lut42.data','basis.lut')
expand=expand.replace('    auto lo=', '    static constexpr Basis66<true> basis{};\n    auto lo=')
schedule=subprocess.check_output([sys.executable,here.parent/'v67/generate.py'],text=True)
schedule=schedule.replace('Seven42','Pair49').replace('unpack66<Rev>(t,w);','static_assert(Rev); expand69(t,w);')
schedule=schedule.replace('#include "tensor.hpp"', '#include "tensor.hpp"\n'+expand)
(dst/'schedule69.hpp').write_text(schedule)
p=dst/'apply.hpp'
s=p.read_text()
a=s.index('        int width=32;')
b=s.index('        GGML_ASSERT(params->wsize',a)
s=s[:a]+'''        bool tensor=!strcmp(std::getenv("TC_KERNEL"),"rev4") && x->ne[1]<=128 && x->ne[1]%4==0;
        int n=tensor?int(x->ne[1]):(b+32<=x->ne[1]?32:b+16<=x->ne[1]?16:1);
'''+s[b:]
s=s.replace('float *y[32];','float *y[128];')
a=s.index('        for(int j=0;j<n;j++) std::fill_n')
b=s.index('        b+=n;',a)
s=s[:a]+'''        if(tensor){
            tensor67<4,true,1,32>(static_cast<const Pair49 *>(w->data),rows,ng,q,y,n);
        }else{
'''+s[a:b]+'''        }
'''+s[b:]
p.write_text('#include "schedule69.hpp"\n'+s)

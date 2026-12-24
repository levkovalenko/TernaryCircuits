from pathlib import Path
import subprocess,sys,shutil
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
src=tree/"ggml/src/ggml-cpu"
subprocess.run([sys.executable,here.parent/"v38/install.py",tree],check=True)
for path in [*here.glob("*.hpp"),here.parent/"v25/vnni.hpp"]:
    shutil.copyfile(path,src/path.name)
file=src/"tc17.hpp"
def patch(a,b):
    s=file.read_text()
    assert s.count(a)==1,a
    file.write_text(s.replace(a,b))
patch('!strcmp(s,"fast35")','!strcmp(s,"fast35") || !strcmp(s,"hybrid39") || !strcmp(s,"auto40")')
patch('static size_t allocation(', '#include "dispatch.hpp"\nstatic size_t allocation(')
patch('    if(accept(w) && mode()>=BIT19)', '''    if(accept(w) && custom39())
        return size_t(ggml_nelements(w)/128)*(select39(w->ne[1],w->ne[0]/128)<=BLOCK25?34:28);
    if(accept(w) && mode()>=BIT19)''')
patch('#include "kernels.hpp"','#include "kernels.hpp"\n#include "routes.hpp"')
patch('#include "runtime.hpp"','#include "runtime.hpp"\n#include "apply.hpp"')
patch('        if(mode()>=BIT19) return pack22','''        if(custom39()){
            int m=t->ne[1],ng=t->ne[0]/128;
            auto route=select39(m,ng);
            GGML_ASSERT(bytes==size_t(m)*ng*28 && data!=t->data);
            fprintf(stderr,"PACK39,%s,%d,%lld\\n",t->name,int(route),(long long)allocation(nullptr,t));
            pack39(t->data,static_cast<const uint8_t *>(data),m,ng,route);
            return 0;
        }
        if(mode()>=BIT19) return pack22''')
patch('        if(mode()>=BIT19) return run22','        if(custom39()) return apply39(params,op);\n        if(mode()>=BIT19) return run22')

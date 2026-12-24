from pathlib import Path
import subprocess,sys,shutil
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
src=tree/"ggml/src/ggml-cpu"
subprocess.run([sys.executable,here.parent/"v39/install.py",tree],check=True)
for path in [here.parent/"v42/seven.hpp",here.parent/"v43/joint43.hpp",here/"rank.hpp",here/"run44.hpp"]:
    shutil.copyfile(path,src/path.name)
(src/"kernel42.hpp").write_bytes(subprocess.check_output([sys.executable,here.parent/"v42/generate.py"]))
def patch(name,a,b):
    f=src/name
    s=f.read_text()
    assert s.count(a)==1,a
    f.write_text(s.replace(a,b))
patch("dispatch.hpp","HYBRID39 };","HYBRID39, SEVEN42, JOINT43 };")
patch("dispatch.hpp","e.route<=HYBRID39","e.route<=JOINT43")
patch("tc17.hpp","*(select39(w->ne[1],w->ne[0]/128)<=BLOCK25?34:28);","*bytes44(select39(w->ne[1],w->ne[0]/128));")
patch("dispatch.hpp","static bool custom39",'''static int bytes44(Route39 r){
    return r==SEVEN42?30:r==JOINT43||r<=BLOCK25?34:28;
}
static bool custom39''')
patch("routes.hpp",'#include "vnni.hpp"','''#include "vnni.hpp"
#define TC_EXTRA44
#include "seven.hpp"
#include "kernel42.hpp"
#include "joint43.hpp"
#include "rank.hpp"
#include "run44.hpp"''')
patch("routes.hpp","    GGML_ASSERT(rows%32==0);","""    GGML_ASSERT(rows%32==0);
    if(route>=SEVEN42) return pack44(dest,src,rows,ng,route==SEVEN42);""")
patch("routes.hpp","    int nt=rows/16;","""    if(route>=SEVEN42) return route44<N>(route==SEVEN42,w,rows,ng,q,y);
    int nt=rows/16;""")
# V41 follow-up uses V39 only. Keep the original route for all other cases.
patch("apply.hpp","        int n=(b+5<=x->ne[1])?5:1;",'''        int n=(b+5<=x->ne[1])?5:1;
        if(route==HYBRID39 && std::getenv("TC41_BLOCK")){
            int bs=atoi(std::getenv("TC41_BLOCK"));
            GGML_ASSERT(bs==5||bs==8||bs==16);
            n=(b+bs<=x->ne[1])?bs:1;
        }''')
patch("apply.hpp","float *y[5];","float *y[16];")
patch("apply.hpp","        if(n==5) route39<5>",'''        if(n==16||n==8){
            for(int j=0;j<n;j++) std::fill_n(y[j],rows,0.f);
            for(int g=0;g<ng;g++){
                auto t=static_cast<const Hybrid39 *>(w->data)+g*(rows/16);
                if(n==16) hybrid39<16>(t,rows/16,q+4*g,4*ng,y);
                else hybrid39<8>(t,rows/16,q+4*g,4*ng,y);
            }
        }
        else if(n==5) route39<5>''')

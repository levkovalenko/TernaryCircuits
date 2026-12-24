"""One fixed layout per tensor. Dispatch by shape before allocation and packing."""
from pathlib import Path
import subprocess
import sys
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
src=tree/"ggml/src/ggml-cpu"
subprocess.run([sys.executable,here.parent/"v35/install.py",tree],check=True)
def patch(file,a,b):
    f=src/file
    s=f.read_text()
    if s.count(a)!=1:
        raise ValueError(a)
    f.write_text(s.replace(a,b))

patch("tc17.hpp",'!strcmp(s,"fast35")','!strcmp(s,"fast35") || !strcmp(s,"mix37")')
patch("tc17.hpp","static size_t allocation(",'''static bool mix37(){
    static const bool result=mode()==W20 && !strcmp(std::getenv("TC17"),"mix37");
    return result;
}
static bool use17(const ggml_tensor *w){
    return mix37() && w->ne[0]!=17408 && w->ne[1]!=17408;
}
static size_t allocation(''')
patch("tc17.hpp","if(accept(w) && mode()>=BIT19)","if(accept(w) && mode()>=BIT19 && !use17(w))")
patch("tc17.hpp","        if(mode()>=BIT19) return pack22",'''        if(mix37()){
            GGML_ASSERT(use17(t)==(strstr(t->name,".ffn_")==nullptr));
            fprintf(stderr,"PACK37,%s,%s,%lld\\n",t->name,use17(t)?"vnni":"fast35",(long long)allocation(nullptr,t));
            if(use17(t)) return pack(t,data,bytes,VNNI);
        }
        if(mode()>=BIT19) return pack22''')
patch("tc17.hpp","        if(mode()>=BIT19) return run22",'''        if(mix37()){
            GGML_ASSERT(params->nth==1);
            const bool vnni=use17(op->src[0]);
            bool ok=vnni?apply(params,op,VNNI):run22(params,op,mode());
            static int calls=0,planes_count=0;
            planes_count+=vnni;
            if(++calls==401) {
                GGML_ASSERT(planes_count==209 && registry22().calls==0);
                fprintf(stderr,"TC37 total=401 vnni=209 ffn=192\\n");
                calls=planes_count=0;
            }
            return ok;
        }
        if(mode()>=BIT19) return run22''')
patch("runtime.hpp",'!strcmp(layout,"fast35")','!strcmp(layout,"fast35") || mix37()')
patch("runtime.hpp",'kind==W20 && !strcmp(variant,"fast35")','kind==W20 && (mix37() || !strcmp(variant,"fast35"))')
patch("runtime.hpp",'reg.weights.size()==401','reg.weights.size()==(mix37()?192u:401u)')
patch("runtime.hpp",'if(++reg.calls==401) {','if(++reg.calls==(mix37()?192:401)) {')
patch("runtime.hpp","        GGML_ASSERT(reg.built==","        if(mix37()) { GGML_ASSERT(reg.built==128 && reg.hits==64); }\n        else GGML_ASSERT(reg.built==")
patch("runtime.hpp",'        fprintf(stderr,"TC22 calls=401', '''        if(mix37()) fprintf(stderr,"TC37 ffn=192 built=128 reused=64\\n");
        else fprintf(stderr,"TC22 calls=401''')

"""Install two modes sharing V20's packed layout, with octets at every width."""
from pathlib import Path
import subprocess
import shutil
import sys

here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
src=tree/"ggml/src/ggml-cpu"
subprocess.run([sys.executable,here.parent/"v22/install.py",tree],check=True)
with (src/"plan31.hpp").open("w") as f:
    subprocess.run([sys.executable,here/"emit.py","31"],stdout=f,check=True)
shutil.copyfile(here/"table.hpp",src/"table.hpp")


def patch(name,old,new):
    p=src/name
    text=p.read_text()
    if text.count(old)!=1:
        raise ValueError(old)
    p.write_text(text.replace(old,new))


patch("tc17.hpp",'if (!strcmp(s,"v20")) return W20;',
      'if (!strcmp(s,"arith8") || !strcmp(s,"lut31")) return W20;')
patch("kernels.hpp","    return rows!=5120", "    if(kind==W20) return true;\n    return rows!=5120")
patch("kernels.hpp","template<bool Packed,int BigCount> static void group22",
      '#include "plan31.hpp"\n#include "table.hpp"\ntemplate<bool Packed,int BigCount,bool Logic=false> static void group22')
patch("kernels.hpp","    uint8_t * t=data;\n    for(int h=0;h<4;++h) {",
      """    uint8_t * t=data;
    if constexpr(Logic) {
        static_assert(!Packed && BigCount==4);
        int8_t x[128];
        for(int h=0;h<4;h++) memcpy(x+32*h,a[h].qs,32);
        table31<nodes31,plan31>(reinterpret_cast<int16_t *>(t),x,output31);
    } else for(int h=0;h<4;++h) {""")
patch("runtime.hpp","    auto w=op->src",'''    const bool logic=kind==W20 && !strcmp(std::getenv("TC17"),"lut31");
    auto w=op->src''')
patch("runtime.hpp","                    if(big22(kind,cur->rows,0))",
      """                    if(logic) group22<false,4,true>(parts,count,a,g);
                    else if(big22(kind,cur->rows,0))""")

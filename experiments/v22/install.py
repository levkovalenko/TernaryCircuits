"""Generate an isolated runner from the unchanged v17 sources."""
from pathlib import Path
import sys
import shutil
import subprocess

here=Path(__file__).resolve().parent
old=here.parent/"v17"
build=Path(sys.argv[1]).resolve()
src=build/"ggml/src/ggml-cpu"
subprocess.run([sys.executable,str(old/"install.py"),str(build)],check=True)
s=(old/"tc17.hpp").read_text()
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)

replace("#include <array>","#include <array>\n#include <string>")
replace("VNNI, PAIR };","VNNI, PAIR, BIT19, C20, W20, C21, W21 };")
replace('        GGML_ABORT("Unknown TC17 mode");','''        if (!strcmp(s,"v19")) return BIT19;
        if (!strcmp(s,"v20c")) return C20;
        if (!strcmp(s,"v20")) return W20;
        if (!strcmp(s,"v21c")) return C21;
        if (!strcmp(s,"v21")) return W21;
        GGML_ABORT("Unknown TC17 mode");''')
replace("    return accept(w) ?",'''    if(accept(w) && mode()>=BIT19)
        return size_t(ggml_nelements(w)/2048)*(mode()==BIT19?548:448);
    return accept(w) ?''')
replace("#ifndef TC17_KERNEL_TEST",'''#include "kernels.hpp"
#ifndef TC17_KERNEL_TEST
#include "runtime.hpp"''')
replace("        if(mode()!=PAIR) return pack","        if(mode()>=BIT19) return pack22(t,data,bytes,mode());\n        if(mode()!=PAIR) return pack")
replace("        if(mode()!=PAIR) return apply","        if(mode()>=BIT19) return run22(params,op,mode());\n        if(mode()!=PAIR) return apply")
for f in ["kernels.hpp","runtime.hpp"]:
    shutil.copyfile(here/f,src/f)
(src/"tc17.hpp").write_text(s)

"""Extend v22 in a scratch build. All three modes use identical VNNI weights."""
import shutil
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
build = Path(sys.argv[1]).resolve()
src = build / "ggml/src/ggml-cpu"
subprocess.run([sys.executable, here.parent / "v22/install.py", build], check=True)
header = src / "tc17.hpp"
s = header.read_text()


def edit(old, new):
    global s
    if s.count(old) != 1:
        raise ValueError(old)
    s = s.replace(old, new)


edit("C21, W21 };", "C21, W21, SHARE25, BLOCK25 };")
edit('        GGML_ABORT("Unknown TC17 mode");', '''        if (!strcmp(s,"share")) return SHARE25;
        if (!strcmp(s,"block")) return BLOCK25;
        GGML_ABORT("Unknown TC17 mode");''')
edit("static const Mode selected =", "const Mode selected =")
edit("if(accept(w) && mode()>=BIT19)", "if(accept(w) && mode()>=BIT19 && mode()<=W21)")
edit('#include "kernels.hpp"', '#include "kernels.hpp"\n#include "vnni.hpp"')
edit('#include "runtime.hpp"', '#include "runtime.hpp"\n#include "shared.hpp"')
edit("        if(mode()>=BIT19) return pack22", """        if(mode()==VNNI || mode()>=SHARE25) {
            registry22().weights.push_back({t->name,int(t->ne[1]),int(t->ne[0]/128),
                                            t->data,{},family22(t->name)});
            return pack(t,data,bytes,VNNI);
        }
        if(mode()>=BIT19) return pack22""")
edit("        if(mode()>=BIT19) return run22", """        if(mode()>=SHARE25) return shared25(params,op,mode());
        if(mode()>=BIT19) return run22""")
for name in ("shared.hpp", "vnni.hpp"):
    shutil.copyfile(here / name, src / name)
header.write_text(s)

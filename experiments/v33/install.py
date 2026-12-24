"""Install compatible modes over v31's common eight-trit layout."""
from pathlib import Path
import subprocess
import sys
import shutil

here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
src=tree/"ggml/src/ggml-cpu"
subprocess.run([sys.executable,here.parent/"v31/install.py",tree],check=True)
shutil.copyfile(here.parent/"v32/stream.hpp",src/"stream.hpp")
shutil.copyfile(here/"split.hpp",src/"split.hpp")

def patch(file,a,b):
    f=src/file
    s=f.read_text()
    if s.count(a)!=1:
        raise ValueError(a)
    f.write_text(s.replace(a,b))

patch("tc17.hpp",'!strcmp(s,"lut31")','!strcmp(s,"lut31") || !strcmp(s,"stream32") || !strcmp(s,"split33")')
patch("kernels.hpp",'#include "table.hpp"','#include "table.hpp"\n#include "stream.hpp"\n#include "split.hpp"')
patch("kernels.hpp",'bool Logic=false','int Logic=0')
patch("kernels.hpp",'        table31<nodes31,plan31>', '''        if constexpr(Logic==2) stream32(reinterpret_cast<int16_t *>(t),x);
        else table31<nodes31,plan31>''')
patch("runtime.hpp",'    const bool logic=','''    const bool stream=kind==W20 && !strcmp(std::getenv("TC17"),"stream32");
    const bool split=kind==W20 && !strcmp(std::getenv("TC17"),"split33");
    const bool logic=''')
patch("runtime.hpp","                    if(logic) group22", """                    if(split) group33(parts,count,a,g);
                    else if(stream) group22<false,4,2>(parts,count,a,g);
                    else if(logic) group22""")

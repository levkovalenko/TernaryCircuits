from pathlib import Path
import subprocess,sys,shutil
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
src=tree/"ggml/src/ggml-cpu"
subprocess.run([sys.executable,here.parent/"v35/install.py",tree],check=True)
(src/"circuit38.hpp").write_bytes(subprocess.check_output([sys.executable,here/"synth.py","--emit"]))
shutil.copyfile(here/"joint.hpp",src/"joint.hpp")
def patch(name,a,b):
    f=src/name
    s=f.read_text()
    assert s.count(a)==1,a
    f.write_text(s.replace(a,b))
patch("kernels.hpp",'#include "group35.hpp"','#include "joint.hpp"\n#include "group35.hpp"')
patch("group35.hpp","bool Old=false","bool Old=false,bool Joint=false")
patch("group35.hpp","    for(int h=0;h<4;h++) for","    if constexpr(Joint) prepare38(lut,a);\n    else for(int h=0;h<4;h++) for")
patch("runtime.hpp","                    if(fast) group35","""                    if(kind==W20 && !strcmp(variant,"joint38")) group35<false,false,true>(parts,count,a,g);
                    else if(fast) group35""")

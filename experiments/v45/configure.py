"""One binary, one chosen token tile per layout. Leave the v17 single-token path intact."""
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
tree = Path(sys.argv[1]).resolve()
subprocess.run([sys.executable, here.parent/"v44/install.py", tree], check=True)
file = tree/"ggml/src/ggml-cpu/apply.hpp"
src = file.read_text()
a = src.index("        int n=")
b = src.index("        GGML_ASSERT(params->wsize", a)
src = src[:a]+"""        GGML_ASSERT(route==BLOCK25 || route==HYBRID39 || route==SEVEN42);
        int width=route==BLOCK25?4:16;
        int n=(b+width<=x->ne[1])?width:1;
"""+src[b:]
a = src.index("        if(n==16")
b = src.index("        else route39<1>",a)
file.write_text(src[:a]+"""        if(n>1){
            for(int j=0;j<n;j++) std::fill_n(y[j],rows,0.f);
            int nt=rows/16;
            for(int g=0;g<ng;g++){
                auto a=q+4*g;
                if(route==BLOCK25) multi25<4>(static_cast<const Tile *>(w->data)+g*nt,nt,a,4*ng,y);
                else if(route==HYBRID39) hybrid39<16>(static_cast<const Hybrid39 *>(w->data)+g*nt,nt,a,4*ng,y);
                else seven42<16>(static_cast<const Seven42 *>(w->data)+g*nt,nt,a,4*ng,y);
            }
        }
"""+src[b:])

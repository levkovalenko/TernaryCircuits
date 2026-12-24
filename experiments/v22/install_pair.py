"""Diagnostic-only patch for the existing v17 pair harness after v22 install."""
from pathlib import Path
import sys

file=Path(sys.argv[1])/"ggml/src/ggml-cpu/tc17.hpp"
text=file.read_text()

def replace(old,new):
    global text
    assert text.count(old)==1,old
    text=text.replace(old,new)

# A 548-byte slot per 16 rows covers either representation. Only half
# boundaries are padded. Each kernel reads its own tightly packed tiles.
replace("if(accept(w) && mode()>=BIT19)",
        "if(accept(w) && mode()==PAIR) return size_t(ggml_nelements(w)/2048)*548;\n    if(accept(w) && mode()>=BIT19)")
replace("which*size_t(part.ne[1])*(part.ne[0]/128)*34",
        "which*size_t(part.ne[1]/16)*(part.ne[0]/128)*548")
replace("i==pq_half(t)?PQ:VNNI","i==pq_half(t)?BIT19:VNNI")
replace("        const int rows=t->ne[1], groups=t->ne[0]/128;",
        "        if(kind==BIT19) return pack22(t,data,bytes,kind);\n        const int rows=t->ne[1], groups=t->ne[0]/128;")
replace("variant==0?PQ:VNNI","variant==0?BIT19:VNNI")
replace("                auto p=a+g*nt;", """                if(kind==BIT19) {
                    GGML_ASSERT(first==0 && end==nt);
                    bit_run22(static_cast<const Bit22 *>(w->data)+size_t(g)*nt,nt,q.data()+4*g,y);
                    continue;
                }
                auto p=a+g*nt;""")
replace("TCPAIR,","TCBITPAIR,")
file.write_text(text)

"""Install the compact V69 schedule and import V70's private padding rules."""
from pathlib import Path
import subprocess
import sys
exp=Path(__file__).resolve().parent.parent
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'

def install(v):
    subprocess.run([sys.executable,exp/v/'configure.py',tree],check=True)

install('v70')
p=dst/'apply.hpp'
source=p.read_text()
work=dst/'tc17.hpp'
padded=work.read_text()
install('v69')
s=p.read_text()
# Keep compact storage, compact expansion, and the original compact control.
size='size=ggml_row_size(GGML_TYPE_Q8_0,ggml_nelements(op->src[1]));'
w=work.read_text()
assert size in w
extra='size+=3*ggml_row_size(GGML_TYPE_Q8_0,op->src[1]->ne[0]);'
assert extra in padded
work.write_text(w.replace(size,size+'\n        '+extra))
body=source[source.index('        const char *name='):source.index('        }else if(n==1){')]
body=body.replace('Seven42','Pair49').replace('fused46<2>','prefill49<2>')
a=s.index('        bool tensor=')
b=s.index('        }else{',a)
p.write_text(s[:a]+body+s[b:])

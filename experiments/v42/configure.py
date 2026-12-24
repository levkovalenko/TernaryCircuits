"""Install the optional block-size comparison into the scratch V44 build."""
from pathlib import Path
import subprocess,sys
here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
subprocess.run([sys.executable,here.parent/"v44/install.py",tree],check=True)
p=tree/"ggml/src/ggml-cpu/apply.hpp"
s=p.read_text()
a=s.index("        if(route==HYBRID39 &&")
b=s.index("        else if(n==5)",a)
fragment=s[a:b]
assert "hybrid39<16>" in fragment and "hybrid39<8>" in fragment
fragment=fragment.replace("route==HYBRID39","route==SEVEN42").replace("Hybrid39","Seven42").replace("hybrid39<","seven42<")
p.write_text(s[:a]+fragment+s[b:])

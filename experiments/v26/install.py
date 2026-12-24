"""Add a second compute path with v19 weights and identical traversal."""
from pathlib import Path
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
build = Path(sys.argv[1]).resolve()
src = build / "ggml/src/ggml-cpu"
subprocess.run([sys.executable, here.parent / "v22/install.py", build], check=True)
header = src / "tc17.hpp"
s = header.read_text().replace("static const Mode selected =", "const Mode selected =")
s = s.replace('if (!strcmp(s,"v19"))', 'if (!strcmp(s,"bool26") || !strcmp(s,"v19"))')
s = s.replace('#include "kernels.hpp"', '#include "kernels.hpp"\n#include "boolean.hpp"')
header.write_text(s)
shutil.copyfile(here / "boolean.hpp", src / "boolean.hpp")
runtime = src / "runtime.hpp"
s = runtime.read_text()
assert s.count("if(kind==BIT19) bit_run22(") == 1
s = s.replace("    auto w=op->src", '''    const bool use26=kind==BIT19 && !strcmp(std::getenv("TC17"),"bool26");
    auto w=op->src''')
s = s.replace("if(kind==BIT19) bit_run22(", """if(use26) bit_run26(static_cast<Bit22 *>(w->data)+size_t(g)*parts[0].tiles,
                                            parts[0].tiles,a,parts[0].y);
                else if(kind==BIT19) bit_run22(""")
runtime.write_text(s)

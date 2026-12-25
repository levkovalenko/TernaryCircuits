"""Use the existing driver and clocks, replace only the sequence of calls."""
from pathlib import Path
import subprocess
import sys
src = subprocess.check_output([sys.executable, "../v58/bench.py"], text=True)
a = src.index('    std::ifstream f("../v41')
b = src.index('    auto piece=', a)
c = src.index('    {\n        std::ofstream ids', b)
d = src.index('    auto forward=', c)
e = src.index('    if(prompt.size()!=1000', d)
f = src.index('    llama_free(ctx)', e)
print(src[:a]+src[b:c]+src[d:e]+Path("suite.cpp").read_text()+src[f:])

"""Install V49, changing only the bijection on valid pair codes."""
from pathlib import Path
import subprocess
import sys
from search import body, solutions

here = Path(__file__).resolve().parent
tree = Path(sys.argv[1]).resolve()
subprocess.run([sys.executable,here.parent/'v49/configure.py',tree],check=True)
_,stride,m,shift = (here/'out/search.txt').read_text().splitlines()[-1].split()
s = int(stride)
params = s,int(m),int(shift)
assert params in solutions()
path = tree/'ggml/src/ggml-cpu/pair.hpp'
source = path.read_text()
assert source.count('81*digit(1)')==1
source = source.replace('81*digit(1)',f'{s}*digit(1)')
start = source.index('    // b=floor')
end = source.index('\n}',start)
path.write_text(source[:start]+body(*params)+source[end:])
test = (here.parent/'v49/test.cpp').read_text()
test = test.replace('a[j]=(i+j)%6561;',f'{{ int z=(i+j)%6561; a[j]=z%81+{s}*(z/81); }}')
test = test.replace('a[j]%81',f'a[j]%{s}').replace('a[j]/81',f'a[j]/{s}')
test = test.replace('../v46/common.hpp','../../v46/common.hpp')
(here/'cache/test.cpp').write_text(test)

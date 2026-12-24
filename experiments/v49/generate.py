"""Preserve the V42 and V46 reduction paths."""
from pathlib import Path
import subprocess
import sys
src=Path(__file__).resolve().parents[1]
print("#define TC_PAIR49")
print('#include "pair.hpp"')
for code in (subprocess.check_output([sys.executable,src/'v42/generate.py'],text=True),
             subprocess.check_output([sys.executable,src/'v46/fuse.py'],text=True)):
    print(code.replace('Seven42','Pair49').replace('seven42','pair49').replace('fused46','prefill49').replace('expand42','expand49'))

from pathlib import Path
import subprocess
import sys
source=subprocess.check_output([sys.executable,Path(__file__).resolve().parents[1]/"v25/bench.py"],text=True)
a=source.index('        if(layout=="vnni")')
b=source.index('        if(setenv',a)
print(source[:a]+'''        if(layout!="arith8" || (name!="arith8" && name!="lut31" && name!="stream32" && name!="split33")) return 7;
'''+source[b:])

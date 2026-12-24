from pathlib import Path
import subprocess
import sys
s=subprocess.check_output([sys.executable,Path(__file__).resolve().parents[1]/"v25/bench.py"],text=True)
a=s.index('        if(layout=="vnni")')
b=s.index('        if(setenv',a)
print(s[:a]+'''        if (layout=="split33") {
            if(name!="split33" && name!="radix34") return 7;
        } else if(layout!="fast35" || (name!="fast35" && name!="direct35")) return 8;
'''+s[b:])

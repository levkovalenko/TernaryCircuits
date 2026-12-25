from pathlib import Path
import subprocess
import sys
src=subprocess.check_output([sys.executable,Path(__file__).resolve().parents[1]/'v68/bench.py'],text=True)
assert src.count('pass<2;pass++){')==1
print(src.replace('pass<2;pass++){','pass<1;pass++){').replace('"v46","v68"','"v57","v69"'))

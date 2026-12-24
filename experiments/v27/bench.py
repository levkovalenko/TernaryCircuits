import subprocess
import sys
from pathlib import Path

source = subprocess.check_output([sys.executable, Path(__file__).resolve().parents[1] / "v25/bench.py"],text=True)
assert "run<0?1:6" in source and 'name!="block"' in source
print(source.replace('name!="block"', 'name!="block" && name!="solo"')
      .replace("run<0?1:6","0"))

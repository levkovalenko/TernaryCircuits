"""Keep peak Linux RSS of the inference process, excluding compilation."""
from pathlib import Path
import resource
import subprocess
import sys

subprocess.run(["taskset", "-c", sys.argv[1], "cache/bench", *sys.argv[2:]], check=True)
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
Path("out", Path(sys.argv[3]).name + ".rss_kib").write_text(f"{rss}\n")

"""Keep the timings of #12. Isolate the warmup and record input IDs by process."""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,"../node_profile")
from instrument import replace

s=subprocess.check_output([sys.executable,"driver.py"],cwd="../storage",text=True)
s=replace(s,'std::ifstream plan("plan.txt")','std::ifstream plan("cache/current.plan")')
s=replace(s,'std::ofstream out("out/"+key+".ids")','std::ofstream out(prefix+"-"+std::to_string(id)+".ids")')
s=replace(s,'        if(key=="legacy"){','''        if(id==0 || key=="legacy"){
            llama_memory_clear(llama_get_memory(ctx),true);''')
s=replace(s,"mp.load_mode=LLAMA_LOAD_MODE_NONE;","mp.load_mode=LLAMA_LOAD_MODE_MMAP;")
print(s)

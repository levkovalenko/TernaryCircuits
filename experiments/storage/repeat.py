"""One independent V58 prefill followed by five decodes from the same state."""
import subprocess
import sys

sys.path.insert(0,"../node_profile")
from instrument import replace

s=subprocess.check_output([sys.executable,"driver.py"],text=True)
s=replace(s,'std::ifstream plan("plan.txt")','std::ifstream plan("cache/repeat.plan")')
s=replace(s,"        std::vector<llama_token> restored(n);",'''        for(int repeat=0;repeat<5;repeat++){
        if(repeat) llama_memory_clear(llama_get_memory(ctx),true);
        std::vector<llama_token> restored(n);''')
s=replace(s,'        if(std::remove(path)) return 10;','')
s=replace(s,'next=forward(id,j+8,&next,1);','''next=forward(repeat,j+8,&next,1);
        }
        if(std::remove(path)) return 10;''')
if "--direct" not in sys.argv:
    s=replace(s,"mp.load_mode=LLAMA_LOAD_MODE_NONE;","mp.load_mode=LLAMA_LOAD_MODE_MMAP;")
print(s)

"""V58 call boundaries. Add a cold request, repeated workloads and memory samples."""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,"../node_profile")
from instrument import replace

s=subprocess.check_output([sys.executable,"../aa/bench.py"],text=True)
s=replace(s,"int main(int argc", '#include "observe.hpp"\nint main(int argc')
s=replace(s,"    auto t=now(CLOCK_MONOTONIC);\n    auto * model",'''    observe("before");
    auto t=now(CLOCK_MONOTONIC);
    auto * model''')
s=replace(s,"    auto * vocab=",'''    observe("loaded");
    inspect(model);
    reset_peak();
    auto init=now(CLOCK_MONOTONIC);
    auto * vocab=''')
s=replace(s,"    auto tokenize=",'''    fprintf(stderr,"INIT,%.9f\\n",now(CLOCK_MONOTONIC)-init);
    observe("context");
    auto tokenize=''')
s=replace(s,"        b.stop();",'''        b.stop();
        sample(run,pos);''')
s=replace(s,'std::ifstream plan("out/plan.txt")','std::ifstream plan("plan.txt")')
a=s.index("        if(!id){")
b=s.index('        fprintf(stderr,"START,',a)
s=s[:a]+'''        mode=arm.c_str();
        if(key=="legacy"){
            auto warm=forward(-1,0,ids.data(),16);
            forward(-1,1,&warm,1);
        }
'''+s[b:]
s=replace(s,'for(int j=0;j<16;j++) next=forward','for(int j=0;j<copy;j++) next=forward')
s=replace(s,'        fprintf(stderr,"DONE,','''        observe(key.c_str());
        fprintf(stderr,"DONE,''')
s=replace(s,'    llama_free(ctx);','''    observe("end");
    llama_free(ctx);''')
s=replace(s,'    llama_model_free(model);','''    llama_model_free(model);
    observe("freed");''')
print(s)

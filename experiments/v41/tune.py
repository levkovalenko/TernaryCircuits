"""Generate a separate 16-token block-size comparison within one V39 load."""
from pathlib import Path
import subprocess,sys
s=subprocess.check_output([sys.executable,Path(__file__).with_name("bench.py")],text=True)
a=s.index("    int lengths[]")
b=s.index("    llama_free(ctx)",a)
print(s[:a]+'''    const char *names[]={"5","8","16"};
    for(int run=-1;run<repeats*3;run++){
        mode=names[run<0?0:(run+run/3)%3];
        if(setenv("TC41_BLOCK",mode,1)) return 8;
        llama_memory_clear(llama_get_memory(ctx),true);
        forward(run,0,prompt.data(),run<0?5:16);
        forward(run,1,&next,1);
    }
'''+s[b:])

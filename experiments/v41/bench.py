"""Generate a longer-prefix version of the v23 measurement harness."""
from pathlib import Path
src=(Path(__file__).resolve().parents[1]/"v23/bench.cpp").read_text()
a=src.index("    llama_token ids[]")
b=src.index("    auto forward=",a)
src=src[:a]+"""    for(int j=5;j<128;j++) prompt[j]=prompt[j%5];
    llama_token next=11751;
"""+src[b:]
a=src.index("    for(int run=-1")
b=src.index("    llama_free(ctx)",a)
print(src[:a]+"""    int lengths[]={8,16,32,64,128};
    for(int run=-1;run<repeats*5;run++) {
        llama_memory_clear(llama_get_memory(ctx),true);
        int count=run<0?5:lengths[(run+2*(run/5))%5];
        forward(run,0,prompt.data(),count);
        forward(run,1,&next,1);
    }
"""+src[b:])

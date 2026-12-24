"""One fixed allocation. Rotate four compatible kernels in a Latin square."""
from pathlib import Path
s=(Path(__file__).resolve().parents[1]/"v23/bench.cpp").read_text()
a=s.index("    for(int run=-1")
b=s.index("    llama_free(ctx)",a)
print(s[:a]+'''    const char *names[]={"direct43","prefix43","eight44","seven44"};
    bool small=std::getenv("TC_SMALL")!=nullptr;
    int modes=small?1:4;
    for(int step=0;step<(repeats+1)*modes;step++){
        int run=step<modes?-1:step-modes;
        mode=small?"seven42":names[(step%modes+step/modes)%modes];
        if(setenv("TC_VARIANT",mode,1)) return 8;
        fprintf(stderr,"STEP,%s,%d\\n",mode,run);
        llama_memory_clear(llama_get_memory(ctx),true);
        forward(run,0,prompt.data(),n);
        for(int i=0;i<(run<0?1:6);++i) forward(run,i+1,ids+i,1);
        probe(mem,run);
    }
'''+s[b:])

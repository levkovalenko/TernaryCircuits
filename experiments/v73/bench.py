"""Six balanced permutations, identical V71 cache and exact greedy replay."""
from pathlib import Path
import subprocess
import sys
exp=Path(__file__).resolve().parents[1]
src=subprocess.check_output([sys.executable,exp/'v58/bench.py'],text=True)
a=src.index('    auto warm=')
b=src.index('    llama_free(ctx)',a)
print(src[:a]+r'''    if(repeats!=6) return 8;
    std::ifstream state("../v71/cache/context.bin",std::ios::binary|std::ios::ate);
    if(!state || state.tellg()<=0) return 9;
    std::vector<uint8_t> data(state.tellg());
    state.seekg(0);
    if(!state.read((char*)data.data(),data.size())) return 10;
    std::ifstream ids("../v58/out/continuation.ids");
    llama_token ref[16];
    for(auto &id:ref) if(!(ids>>id)) return 11;
    const char *names[]={"control","shared","direct"};
    const char *kernels[]={"b32F","shared","direct"};
    auto select=[&](int k){
        mode=names[k];
        prefix=std::string(argv[2])+"-"+mode;
        if(setenv("TC_KERNEL",kernels[k],1)) throw std::runtime_error("kernel");
        llama_memory_clear(llama_get_memory(ctx),true);
        if(llama_state_set_data(ctx,data.data(),data.size())!=data.size())
            throw std::runtime_error("state");
    };
    for(int k=0;k<3;k++){
        select(k);
        if(forward(-1,8,ref,1)!=ref[1]) return 12;
    }
    for(int r=0;r<6;r++) for(int p=0;p<3;p++){
        select((r+(r<3?p:2-p))%3);
        llama_token next=ref[0];
        for(int i=0;i<16;i++){
            if(next!=ref[i]) return 13;
            next=forward(r,8+i,&next,1);
        }
    }
    rusage ru{};
    if(getrusage(RUSAGE_SELF,&ru)) return 14;
    fprintf(stderr,"PEAK_KIB,%ld\n",ru.ru_maxrss);
'''+src[b:])

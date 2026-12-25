"""Generate a benchmark with two full prefills, free rollouts and fixed-prefix checks."""
from pathlib import Path
import subprocess
import sys
exp=Path(__file__).resolve().parents[1]
src=subprocess.check_output([sys.executable,exp/'v58/bench.py'],text=True)
a=src.index('    auto warm=')
b=src.index('    llama_free(ctx)',a)
print(src[:a]+r'''    bool compact=!strcmp(mode,"v80");
    auto warm=forward(-1,0,prompt.data(),16);
    forward(-1,1,&warm,1);
    llama_token first=0;
    for(int r=0;r<2;r++){
        llama_memory_clear(llama_get_memory(ctx),true);
        for(int j=0;j<8;j++)
            first=forward(r,j,prompt.data()+128*j,j==7?104:128);
    }
    std::vector<uint8_t> snapshot(llama_state_get_size(ctx));
    auto written=llama_state_get_data(ctx,snapshot.data(),snapshot.size());
    if(!written || written>snapshot.size()) return 8;
    std::vector<llama_token> ids(16);
    std::ifstream in("../v58/out/continuation.ids");
    for(auto &id:ids) if(!(in>>id)) return 9;
    if(first!=ids.front() || repeats!=8) return 10;
    const char *names[]={"v71","one","eighth","history"};
    const char *kernels[]={"adaptive","one","eighth","history"};
    int epoch=0;
    for(int r=0;r<=repeats;r++) for(int p=0;p<(compact?1:4);p++){
        int k=(r+(r<4?p:3-p))%4;
        mode=compact?"v80":names[k];
        prefix=std::string(argv[2])+"-"+mode;
        if(setenv("TC_EPOCH",std::to_string(++epoch).c_str(),1)||
           setenv("TC_KERNEL",compact?"adaptive":kernels[k],1)) return 11;
        llama_memory_clear(llama_get_memory(ctx),true);
        if(llama_state_set_data(ctx,snapshot.data(),written)!=written) return 12;
        llama_token next=first;
        for(int i=0;i<16;++i){
            if(r==repeats) next=ids[i];
            if((compact || !k) && next!=ids[i]) return 13;
            next=forward(r,i+8,&next,1);
        }
    }
    rusage ru{};
    if(getrusage(RUSAGE_SELF,&ru)) return 14;
    fprintf(stderr,"PEAK_KIB,%ld\n",ru.ru_maxrss);
'''+src[b:])

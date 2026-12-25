"""Interleave full, independent prefill contexts with opposite order on pass two."""
from pathlib import Path
import subprocess
import sys
src=subprocess.check_output([sys.executable,Path(__file__).resolve().parents[1]/'v58/bench.py'],text=True)
a=src.index('    auto warm=')
b=src.index('    llama_free(ctx)',a)
print(src[:a]+r'''    auto *other=llama_init_from_model(model,cp);
    if(!other) return 8;
    llama_context *contexts[]={ctx,other};
    const char *names[]={"v46","v68"};
    auto select=[&](int k){
        ctx=contexts[k];
        mode=names[k];
        prefix=std::string(argv[2])+"-"+mode;
        if(setenv("TC_KERNEL",k?"rev4":"b32F",1)) throw std::runtime_error("kernel");
    };
    for(int k=0;k<2;k++){
        select(k);
        auto warm=forward(-1,0,prompt.data(),16);
        forward(-1,1,&warm,1);
    }
    llama_token first[2];
    for(int pass=0;pass<2;pass++){
        for(auto c:contexts) llama_memory_clear(llama_get_memory(c),true);
        for(int j=0;j<8;j++){
            for(int p=0;p<2;p++){
                int k=(pass+j+p)%2;
                select(k);
                first[k]=forward(pass,j,prompt.data()+128*j,j==7?104:128);
            }
            if(first[0]!=first[1]) return 9;
        }
    }
    std::vector<uint8_t> states[2];
    for(int k=0;k<2;k++){
        select(k);
        states[k].resize(llama_state_get_size(ctx));
        auto n=llama_state_get_data(ctx,states[k].data(),states[k].size());
        if(!n || n>states[k].size()) return 10;
        states[k].resize(n);
    }
    std::vector<llama_token> ids(16);
    std::ifstream in("../v58/out/continuation.ids");
    for(auto &id:ids) if(!(in>>id)) return 11;
    for(int run=0;run<repeats;run++) for(int p=0;p<2;p++){
        int k=(run+p)%2;
        select(k);
        llama_memory_clear(llama_get_memory(ctx),true);
        if(llama_state_set_data(ctx,states[k].data(),states[k].size())!=states[k].size()) return 12;
        llama_token next=first[k];
        for(int i=0;i<16;++i){
            if(ids[i]!=next) return 13;
            next=forward(run,i+8,&ids[i],1);
        }
    }
    rusage ru{};
    if(getrusage(RUSAGE_SELF,&ru)) return 14;
    fprintf(stderr,"PEAK_KIB,%ld\n",ru.ru_maxrss);
    llama_free(contexts[1]);
    ctx=contexts[0];
'''+src[b:])

from pathlib import Path
import subprocess
import sys
src=subprocess.check_output([sys.executable,Path(__file__).resolve().parents[1]/'v58/bench.py'],text=True)
a=src.index('    if(prompt.size()!=1000)')
b=src.index('    llama_free(ctx)',a)
print(src[:a]+r'''    if(prompt.size()!=1000) return 7;
    const char *names[]={"v46","pad2","tensor"};
    const char *kernels[]={"b32F","pad2","rev4"};
    auto select=[&](int k){
        mode=names[k];
        prefix=std::string(argv[2])+"-"+mode;
        if(setenv("TC_KERNEL",kernels[k],1)) throw std::runtime_error("kernel");
        llama_memory_clear(llama_get_memory(ctx),true);
    };
    for(int k=0;k<3;k++){
        select(k);
        forward(-1,0,prompt.data(),31);
    }
    const int lengths[]={31,32};
    for(int run=0;run<repeats;run++) for(int j=0;j<2;j++){
        int pos=(run+j)%2;
        for(int p=0;p<3;p++){
            int k=(run+(run<3?p:2-p))%3;
            select(k);
            forward(run,pos,prompt.data(),lengths[pos]);
        }
    }
    rusage ru{};
    if(getrusage(RUSAGE_SELF,&ru)) return 8;
    fprintf(stderr,"PEAK_KIB,%ld\n",ru.ru_maxrss);
'''+src[b:])

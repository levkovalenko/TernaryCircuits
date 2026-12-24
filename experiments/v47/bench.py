"""Use V45 forward timings, exact prompt and dump naming with one row per call."""
from pathlib import Path
import subprocess
import sys
src=subprocess.check_output([sys.executable,Path(__file__).resolve().parents[1]/'v45/bench.py'],text=True)
a=src.index('    for(int run=-1')
b=src.index('    llama_free(ctx)',a)
print(src[:a]+r'''    auto choose=[&](const char *name){
        if(setenv("TC_KERNEL",name,1)) throw std::runtime_error("setenv");
        mode=name;
    };
    choose("base");
    auto warm=forward(-1,0,prompt.data(),16);
    forward(-1,1,&warm,1);
    llama_memory_clear(llama_get_memory(ctx),true);
    const char *pp[]={"base","b32F","b32"};
    const char *tg[]={"base","streamF","fused","S12","F8"};
    for(int run=0;run<repeats*3;run++){
        llama_memory_clear(llama_get_memory(ctx),true);
        choose(pp[(run+run/3)%3]);
        llama_token first=0;
        for(int i=0;i<8;i++) first=forward(run,i,prompt.data()+128*i,128);
        if(run==0){
            std::vector<uint8_t> snapshot(llama_state_get_size(ctx));
            auto written=llama_state_get_data(ctx,snapshot.data(),snapshot.size());
            if(!written || written>snapshot.size()) return 9;
            fprintf(stderr,"SNAPSHOT,%zu\n",written);
            for(int trial=0;trial<25;trial++){
                llama_memory_clear(llama_get_memory(ctx),true);
                if(llama_state_set_data(ctx,snapshot.data(),written)!=written) return 10;
                choose(tg[(trial*2+trial/5)%5]);
                llama_token next=first;
                for(int i=0;i<16;++i) next=forward(trial,8+i,&next,1);
            }
        }
        rusage usage{};
        if(getrusage(RUSAGE_SELF,&usage)) return 8;
        fprintf(stderr,"PEAK_KIB,%d,%ld\n",run,usage.ru_maxrss);
    }
'''+src[b:])

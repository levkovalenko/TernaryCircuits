"""One real 1000-token prompt per process, then repeated 16-step decode."""
from pathlib import Path
import subprocess
import sys
src=subprocess.check_output([sys.executable,Path(__file__).resolve().parents[1]/'v45/bench.py'],text=True)
src=src.replace('1024-end.size()', '1000-end.size()').replace('prompt.size()<1024','prompt.size()<1000')
src=src.replace('std::getenv("TC17")','std::getenv("TC_LABEL")')
a=src.index('    for(int run=-1')
b=src.index('    llama_free(ctx)',a)
print(src[:a]+r'''    if(prompt.size()!=1000) return 7;
    auto warm=forward(-1,0,prompt.data(),16);
    forward(-1,1,&warm,1);
    llama_memory_clear(llama_get_memory(ctx),true);
    llama_token first=0;
    for(int j=0;j<8;j++)
        first=forward(0,j,prompt.data()+128*j,j==7?104:128);
    std::vector<uint8_t> snapshot(llama_state_get_size(ctx));
    auto written=llama_state_get_data(ctx,snapshot.data(),snapshot.size());
    if(!written || written>snapshot.size()) return 8;
    fprintf(stderr,"SNAPSHOT,%zu\n",written);
    std::vector<llama_token> ids(16);
    bool stock=!strcmp(mode,"stock");
    if(!stock){
        std::ifstream in("out/continuation.ids");
        for(auto &id:ids) if(!(in>>id)) return 9;
    }
    for(int run=0;run<repeats;run++){
        if(run){
            llama_memory_clear(llama_get_memory(ctx),true);
            if(llama_state_set_data(ctx,snapshot.data(),written)!=written) return 10;
        }
        llama_token next=first;
        for(int i=0;i<16;++i){
            if(stock && !run) ids[i]=next;
            if(ids[i]!=next) fprintf(stderr,"DIFF,%d,%d,%d,%d\n",run,i,ids[i],next);
            next=forward(run,i+8,&ids[i],1);
        }
        if(stock && !run){
            std::ofstream out("out/continuation.ids"),answer("out/continuation.txt");
            for(auto id:ids){ out<<id<<'\n'; answer<<piece(id); }
        }
        rusage ru{};
        if(getrusage(RUSAGE_SELF,&ru)) return 11;
        fprintf(stderr,"RSS,%d,%ld\n",run,ru.ru_maxrss);
    }
'''+src[b:])

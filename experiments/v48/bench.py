"""One fixed prefill, six alternating pairs, then an untimed capture."""
from pathlib import Path
import subprocess
import sys
src=subprocess.check_output([sys.executable,Path(__file__).resolve().parents[1]/'v47/bench.py'],text=True)
a=src.index('    const char *pp[]')
b=src.index('    llama_free(ctx)',a)
print(src[:a]+r'''    choose("b32F");
    llama_token first=0;
    for(int i=0;i<8;i++) first=forward(0,i,prompt.data()+128*i,128);
    std::vector<uint8_t> snapshot(llama_state_get_size(ctx));
    auto written=llama_state_get_data(ctx,snapshot.data(),snapshot.size());
    if(!written || written>snapshot.size()) return 9;
    std::ofstream state("cache/context.bin",std::ios::binary);
    if(!state.write((char*)snapshot.data(),written)) return 11;
    state.close();
    for(int trial=0;trial<=12;trial++){
        llama_memory_clear(llama_get_memory(ctx),true);
        if(llama_state_set_data(ctx,snapshot.data(),written)!=written) return 10;
        bool capture=trial==12;
        choose(capture || (trial+trial/2)%2==0?"base":"fused");
        if(setenv("TC_TRACE",capture?"capture":mode,1)) return 12;
        llama_token next=first;
        for(int i=0;i<(capture?64:16);++i){
            if(i>=16 && llama_vocab_is_eog(vocab,next)) break;
            next=forward(trial,8+i,&next,1);
        }
    }
'''+src[b:])

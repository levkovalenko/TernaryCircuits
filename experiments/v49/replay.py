from pathlib import Path
import subprocess
import sys
src=subprocess.check_output([sys.executable,Path(__file__).resolve().parents[1]/'v45/bench.py'],text=True)
a=src.index('    for(int run=-1')
b=src.index('    llama_free(ctx)',a)
print(src[:a]+r'''    std::ifstream saved("../v48/cache/context.bin",std::ios::binary|std::ios::ate);
    if(!saved || saved.tellg()<=0) return 7;
    std::vector<uint8_t> snapshot(saved.tellg());
    saved.seekg(0);
    if(!saved.read((char*)snapshot.data(),snapshot.size())) return 8;
    for(int run=-1;run<repeats;run++){
        llama_memory_clear(llama_get_memory(ctx),true);
        if(llama_state_set_data(ctx,snapshot.data(),snapshot.size())!=snapshot.size()) return 9;
        llama_token next=15729; // top-1 at the last v45 prefix position
        for(int i=0;i<(run<0?2:16);i++) next=forward(run,8+i,&next,1);
    }
'''+src[b:])

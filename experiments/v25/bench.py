"""Reuse v23 instrumentation. Switch compatible kernels after clearing state."""
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "v23/bench.cpp").read_text()
start = source.index("    for(int run=-1;")
end = source.index("    llama_free(ctx);", start)
print(source[:start].replace("    if(argc!=4)", "    if(argc<5)").replace(
    '    std::string prefix=argv[2];', '    std::string prefix;') + """
    std::string layout(mode);
    for(int step=0;step<argc-4;step++) {
        mode=argv[4+step];
        std::string name(mode);
        if(layout=="vnni") {
            if(name!="vnni" && name!="share" && name!="block") return 7;
        } else if(layout!="v19" || (name!="v19" && name!="bool26")) return 8;
        if(setenv("TC17",mode,1)) return 9;
        prefix=std::string(argv[2])+"-"+std::to_string(step);
        fprintf(stderr,"MODE,%d,%s\\n",step,mode);
        llama_memory_clear(llama_get_memory(ctx),true);
        int run=step<repeats?-1:step-repeats;
        forward(run,0,prompt.data(),n);
        for(int i=0;i<(run<0?1:6);++i) forward(run,i+1,ids+i,1);
        probe(mem,run);
    }
""" + source[end:])

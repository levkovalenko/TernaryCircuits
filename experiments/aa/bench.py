from pathlib import Path
import subprocess
import sys
root=Path(__file__).resolve().parent
src=subprocess.check_output([sys.executable,root.parent/'v58/bench.py'],text=True)
a=src.index('    std::ifstream f("../v41')
b=src.index('    auto forward=',a)
c=src.index('    if(prompt.size()!=1000',b)
d=src.index('    llama_free(ctx)',c)
print(src[:a]+src[b:c]+r'''
    std::ifstream plan("out/plan.txt");
    std::string suite,key,arm;
    int id,n,round,copy,seen=0;
    while(plan>>id>>suite>>key>>n>>round>>arm>>copy){
        if(id!=seen++) return 4;
        std::vector<llama_token> ids;
        if(suite=="cal"){
            std::ifstream f("../v84/out/"+key+".ids");
            int x;
            while(f>>x) ids.push_back(x);
            if(int(ids.size())!=n) return 5;
        }else{
            std::ifstream f(key=="article"?"../v1/README.md":key+".txt");
            std::string text((std::istreambuf_iterator<char>(f)),{});
            ids=tokenize(text);
            if(int(ids.size())<n) return 6;
            ids.resize(n);
        }
        {
            std::ofstream out("out/"+key+".ids");
            for(auto x:ids) out<<x<<'\n';
            if(!out) return 7;
        }
        if(!id){
            auto warm=forward(-1,0,ids.data(),16);
            forward(-1,1,&warm,1);
        }
        mode=arm.c_str();
        fprintf(stderr,"START,%d,%s,%s,%s\n",id,suite.c_str(),key.c_str(),mode);
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_token first=0;
        for(int j=0;j<n;j+=128) first=forward(id,j/128,ids.data()+j,std::min(128,n-j));
        // Identical snapshot path and storage for the two arms. No state survives a run.
        const char *path="cache/pair.state";
        if(!llama_state_save_file(ctx,path,ids.data(),ids.size())) return 8;
        llama_memory_clear(llama_get_memory(ctx),true);
        std::vector<llama_token> restored(n);
        size_t used=0;
        if(!llama_state_load_file(ctx,path,restored.data(),n,&used) || used!=ids.size() || restored!=ids) return 9;
        if(std::remove(path)) return 10;
        auto next=first;
        for(int j=0;j<16;j++) next=forward(id,j+8,&next,1);
        fprintf(stderr,"DONE,%d\n",id);
    }
    if(seen!=repeats) return 11;
'''+src[d:])

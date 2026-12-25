"""Generate one driver for the unmodified engine and the experimental build."""
from pathlib import Path
import subprocess
import sys
exp=Path(__file__).resolve().parents[1]
src=subprocess.check_output([sys.executable,exp/'v58/bench.py'],text=True)
a=src.index('    std::ifstream f("../v41')
b=src.index('    auto forward=',a)
c=src.index('    if(prompt.size()!=1000',b)
d=src.index('    llama_free(ctx)',c)
print(src[:a].replace('argc!=4','argc<4').replace('std::stoi(argv[3])','2')+src[b:c]+r'''
    const bool stock=!strcmp(mode,"stock") || !strcmp(mode,"original");
    int epoch=0;
    for(int i=0;i<argc-3;i++){
        std::string key=argv[i+3];
        const bool legacy=key=="legacy";
        const bool large=legacy || key=="fresh";
        std::vector<llama_token> ids;
        if(legacy){
            std::ifstream f("../v58/out/prompt.ids");
            int id;
            while(f>>id) ids.push_back(id);
            if(ids.size()!=1000) return 4;
        }else{
            std::ifstream f(large?"../v80/compare.py":key+".txt");
            std::string text((std::istreambuf_iterator<char>(f)),{});
            ids=tokenize(text);
            size_t want=large?1000:64;
            if(ids.size()<want) return 5;
            ids.resize(want);
        }
        const std::string tag=std::string(argv[2])+"-"+key;
        std::ofstream record(tag+".ids");
        for(auto id:ids) record<<id<<'\n';
        if(i==0){
            auto warm=forward(-1,0,ids.data(),16);
            forward(-1,1,&warm,1);
        }
        auto select=[&](const char *name,const char *kernel){
            mode=name;
            prefix=tag+"-"+mode;
            if(setenv("TC_KERNEL",kernel,1)||setenv("TC_EPOCH",std::to_string(++epoch).c_str(),1)) abort();
        };
        auto prefill=[&](int run){
            llama_memory_clear(llama_get_memory(ctx),true);
            llama_token first=0;
            for(int j=0;j<int(ids.size());j+=128)
                first=forward(run,j/128,ids.data()+j,std::min<int>(128,ids.size()-j));
            return first;
        };
        fprintf(stderr,"CASE,%s\n",key.c_str());
        if(stock){
            select("stock","adaptive");
            auto first=prefill(0);
            std::vector<uint8_t> state(llama_state_get_size(ctx));
            auto n=llama_state_get_data(ctx,state.data(),state.size());
            if(!n || n>state.size()) return 6;
            for(int r=0;r<repeats;r++){
                llama_memory_clear(llama_get_memory(ctx),true);
                if(llama_state_set_data(ctx,state.data(),n)!=n) return 7;
                auto next=first;
                for(int j=0;j<16;j++) next=forward(r,8+j,&next,1);
            }
        }else{
            // On long inputs, compare the full exact combination against
            // V71. Isolate the intermediate quartet schedule on short cases.
            const char *names[]={"v71","v81","v82","v83","v84","eighth"};
            const char *kernels[]={"adaptive","quartet","unique"};
            std::string states[3];
            llama_token first[3]={};
            auto reset=[&](int k){
                auto &state=states[k];
                llama_memory_clear(llama_get_memory(ctx),true);
                std::vector<llama_token> restored(ids.size());
                size_t used=0;
                if(!llama_state_load_file(ctx,state.c_str(),restored.data(),restored.size(),&used)
                   || used!=ids.size() || restored!=ids) abort();
            };
            const int count=large?2:3;
            for(int r=0;r<(large?1:2);r++) for(int j=0;j<count;j++){
                int k=(i+(r?count-1-j:j))%count;
                if(large && k==1) k=2;
                select(names[k],kernels[k]);
                fprintf(stderr,"PREFILL,%s,%d\n",mode,r);
                auto top=prefill(r);
                if(!r){
                    first[k]=top;
                    auto &state=states[k];
                    state=tag+"-"+mode+".state";
                    if(!llama_state_save_file(ctx,state.c_str(),ids.data(),ids.size())) return 8;
                }else if(top!=first[k]) return 9;
            }
            if(first[0]!=first[2] || (!large && first[0]!=first[1])) return 10;
            std::vector<int> order=large?std::vector<int>{0,2,3,4}:std::vector<int>{0,1,2,3,4};
            std::vector<llama_token> fixed;
            for(int r=0;r<(large?4:2);r++) for(int j=0;j<int(order.size());j++){
                int z=int(order.size());
                int k=order[(i+r/2+(r%2?z-1-j:j))%z];
                select(names[k],k>=3?"energy":"adaptive");
                int parent=k==3?0:k==4?2:k;
                reset(parent);
                auto next=first[parent];
                for(int pos=0;pos<16;pos++){
                    if(!r && !k) fixed.push_back(next);
                    next=forward(r,pos+8,&next,1);
                }
            }
            // Same forced inputs for the previous approximation and both new
            // approximate paths. The control free path already used these IDs.
            if(fixed.size()!=16) return 11;
            for(int k:{3,4,5}){
                select(names[k],k==5?"eighth":"energy");
                reset(k==4?2:0);
                for(int pos=0;pos<16;pos++) forward(9,8+pos,&fixed[pos],1);
            }
            for(auto &path:states) if(!path.empty() && std::remove(path.c_str())) return 12;
        }
    }
'''+src[d:])

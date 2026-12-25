    // Embedded by make_bench.py inside main after creating the model and forward().
    bool stock=!strcmp(mode,"stock"), legacy=!strcmp(mode,"legacy");
    const char *names[]={"v42","v79","v83","prism"};
    const char *kernels[]={"adaptive","eighth","energy","adaptive"};
    const std::string base=argv[2];
    if(base!="cache/stock" && base!="cache/test" && base!="cache/legacy") return 15;
    std::ifstream in("inputs.txt");
    std::string key,tag;
    int seen=0,n,ng,nb,epoch=0;
    while(in>>key>>n>>ng>>nb){
        if(n!=32 || ng<2 || nb!=20) return 4;
        std::vector<llama_token> ids(n),gold(ng),bare(nb);
        for(auto p:{&ids,&gold,&bare}) for(auto &x:*p) if(!(in>>x)) return 5;
        if(!llama_vocab_is_eog(vocab,gold.back())) return 6;
        if(legacy){
            key="legacy";
            ids.resize(1000);
            std::ifstream reg("../v84/out/legacy.ids");
            for(auto &x:ids) if(!(reg>>x)) return 7;
        }
        auto select=[&](int k,std::string path){
            tag=key+"_"+names[k]+"_"+path;
            mode=tag.c_str();
            prefix=base+"/"+tag;
            if(setenv("TC_KERNEL",kernels[k],1)||setenv("TC_EPOCH",std::to_string(++epoch).c_str(),1)) abort();
        };
        if(!seen){
            select(stock?3:0,"warm");
            auto first=forward(-1,0,ids.data(),16);
            forward(-1,1,&first,1);
        }
        const int variants=stock?1:3;
        const std::string snap=base+"/state";
        llama_token first=0;
        for(int r=0;r<repeats;r++){
            if(!legacy || !r){
                select(stock?3:0,"prefill");
                fprintf(stderr,"START,%s,%d\n",mode,r);
                llama_memory_clear(llama_get_memory(ctx),true);
                for(int j=0;j<int(ids.size());j+=128)
                    first=forward(r,j/128,ids.data()+j,std::min<int>(128,ids.size()-j));
                if(!llama_state_save_file(ctx,snap.c_str(),ids.data(),ids.size())) return 8;
                if(system(("sha256sum "+snap+" >&2").c_str())) return 9;
            }
            for(int pass=0;pass<(legacy?1:2);pass++) for(int j=0;j<variants;j++){
                bool fixed=!legacy && (pass+r+seen)%2;
                int k=stock?3:(seen+int(fixed)+(r%2?2-j:j))%3;
                select(k,legacy?"reg":fixed?"fixed":"free");
                fprintf(stderr,"STEP,%s,%d\n",mode,r);
                llama_memory_clear(llama_get_memory(ctx),true);
                std::vector<llama_token> restored(ids.size());
                size_t used=0;
                if(!llama_state_load_file(ctx,snap.c_str(),restored.data(),ids.size(),&used)
                   || used!=ids.size() || restored!=ids) return 10;
                auto next=first;
                int limit=legacy?16:fixed?ng-1:(key=="series"?79:15);
                for(int i=0;i<limit;i++){
                    if(fixed) next=gold[i];
                    if(!legacy && llama_vocab_is_eog(vocab,next)) break;
                    next=forward(r,8+i,&next,1);
                }
            }
        }
        if(std::remove(snap.c_str())) return 11;
        rusage ru{};
        if(getrusage(RUSAGE_SELF,&ru)) return 12;
        fprintf(stderr,"PEAK,%s,%ld\n",key.c_str(),ru.ru_maxrss);
        ++seen;
        if(legacy) break;
    }
    if(seen!=(legacy?1:8)) return 13;
    std::ofstream pieces(base+"/pieces.tsv");
    for(int id=0;id<nv;id++){
        pieces<<id<<'\t'<<llama_vocab_is_eog(vocab,id)<<'\t';
        for(unsigned char c:piece(id)){
            const char *digits="0123456789abcdef";
            pieces<<digits[c/16]<<digits[c%16];
        }
        pieces<<'\n';
    }
    if(!pieces) return 14;

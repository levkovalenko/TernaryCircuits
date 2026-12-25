    std::ifstream in("../answers/inputs.txt");
    std::string key;
    int n,g,b,run=0;
    std::vector<llama_token> longer,history;
    while(in>>key>>n>>g>>b){
        if(n!=32 || b!=20 || g<2) return 4;
        std::vector<llama_token> ids(n),gold(g),bare(b);
        for(auto p:{&ids,&gold,&bare}) for(auto &x:*p) if(!(in>>x)) return 5;
        if(!run){
            auto warm=forward(-1,0,ids.data(),16);
            forward(-1,1,&warm,1);
        }
        // Capture every prompt and the first decode call. These calls are untimed for performance purposes.
        record_inputs=true;
        llama_memory_clear(llama_get_memory(ctx),true);
        forward(run,0,ids.data(),n);
        forward(run,8,gold.data(),1);
        if(gold.size()>history.size()){
            longer=ids;
            history=gold;
        }
        ++run;
    }
    if(run!=8 || history.size()!=44) return 6;
    record_inputs=false;
    mode="timing";
    llama_memory_clear(llama_get_memory(ctx),true);
    forward(run,0,longer.data(),longer.size());
    const char *path="cache/fixed.state";
    if(!llama_state_save_file(ctx,path,longer.data(),longer.size())) return 7;
    llama_memory_clear(llama_get_memory(ctx),true);
    size_t used=0;
    std::vector<llama_token> ids(longer.size());
    if(!llama_state_load_file(ctx,path,ids.data(),ids.size(),&used) || used!=ids.size() || ids!=longer) return 8;
    if(std::remove(path)) return 9;
    for(int i=0;i<int(history.size())-1;i++) forward(run,8+i,&history[i],1);
    rusage ru{};
    if(getrusage(RUSAGE_SELF,&ru)) return 10;
    fprintf(stderr,"PEAK,%ld\n",ru.ru_maxrss);

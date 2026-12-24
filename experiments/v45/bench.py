"""Generate a 1024-token streaming prefill and greedy decode using the v23 clocks."""
from pathlib import Path
src=(Path(__file__).resolve().parents[1]/"v23/bench.cpp").read_text()
src=src.replace("LLAMA_LOAD_MODE_MMAP","LLAMA_LOAD_MODE_NONE").replace("cp.n_ctx=256","cp.n_ctx=1280")
a=src.index("    std::string text=")
b=src.index("    auto forward=",a)
src=src[:a]+r'''    auto tokenize=[&](const std::string &text){
        std::vector<llama_token> ids(text.size()+16);
        int n=llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),false,true);
        if(n<=0) throw std::runtime_error("tokenize");
        ids.resize(n);
        return ids;
    };
    std::ifstream f("../v41/README.md");
    std::string doc((std::istreambuf_iterator<char>(f)),{});
    auto prompt=tokenize("<|im_start|>user\n"+doc);
    auto end=tokenize("\n\nКакие две версии сравниваются в эксперименте и какая быстрее при генерации? Объясни на русском языке со ссылкой на числа из таблицы.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    if(prompt.size()<1024 || end.size()>128) throw std::runtime_error("input size");
    prompt.resize(1024-end.size());
    prompt.insert(prompt.end(),end.begin(),end.end());
    auto piece=[&](llama_token token){
        char buf[1024];
        int n=llama_token_to_piece(vocab,token,buf,sizeof(buf),0,true);
        if(n<0) throw std::runtime_error("piece");
        return std::string(buf,n);
    };
    {
        std::ofstream ids(prefix+".ids"),txt(prefix+".txt");
        for(auto id:prompt){ ids<<id<<'\n'; txt<<piece(id); }
    }
''' +src[b:]
src=src.replace("pos?int(*tokens):-1","count==1?int(*tokens):-1").replace("        fflush(stdout);","        fflush(stdout);\n        return llama_token(top);")
a=src.index("    for(int run=-1")
b=src.index("    llama_free(ctx)",a)
print(src[:a]+r'''    for(int run=-1;run<repeats;++run) {
        llama_memory_clear(llama_get_memory(ctx),true);
        if(run<0) {
            auto warm=forward(run,0,prompt.data(),16);
            forward(run,1,&warm,1);
            continue;
        }
        llama_token next=0;
        for(int i=0;i<8;i++) next=forward(run,i,prompt.data()+128*i,128);
        std::ofstream answer(prefix+"-"+std::to_string(run)+".txt");
        for(int i=0;i<16;++i){
            answer<<piece(next);
            next=forward(run,8+i,&next,1);
        }
        rusage usage{};
        if(getrusage(RUSAGE_SELF,&usage)) return 8;
        fprintf(stderr,"PEAK_KIB,%d,%ld\n",run,usage.ru_maxrss);
    }
'''+src[b:])

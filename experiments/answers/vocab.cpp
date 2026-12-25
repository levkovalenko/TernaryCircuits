#include "llama.h"
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv){
    if(argc!=2) return 1;
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.vocab_only=true;
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model) return 2;
    auto vocab=llama_model_get_vocab(model);
    std::string line;
    while(std::getline(std::cin,line)){
        auto pos=line.find('\t');
        auto end=line.rfind('\t');
        if(pos==std::string::npos || pos==end) return 3;
        std::string body=line.substr(pos+1,end-pos-1);
        std::string suffix=line.substr(end+1);
        auto encode=[&](const std::string &text){
            std::vector<llama_token> ids(text.size()+4);
            int n=llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),false,true);
            if(n<=0) std::abort();
            ids.resize(n);
            return ids;
        };
        auto prompt=encode("<|im_start|>user\n"+body+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        auto bare=encode(body);
        auto gold=encode(suffix+"<|im_end|>");
        if(gold.back()!=llama_vocab_eos(vocab)) return 4;
        std::cout<<line.substr(0,pos)<<' '<<prompt.size()<<' '<<gold.size()<<' '<<bare.size();
        for(auto &tokens:{prompt,gold,bare}) for(auto x:tokens) std::cout<<' '<<x;
        std::cout<<'\n';
    }
    llama_model_free(model);
    llama_backend_free();
}

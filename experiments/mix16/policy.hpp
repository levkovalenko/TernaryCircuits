// Fixed 2x2. Membership is a property of the frozen network, not token content.
enum class Mode12 { Dict, Gate, Tail, Hybrid, Owned, Cache };
static Mode12 storage_mode(){
    static const Mode12 selected=[](){
        const auto m=std::getenv("TC_STORAGE");
        GGML_ASSERT(m);
        if(!strcmp(m,"C")) return Mode12::Dict;
        if(!strcmp(m,"A")) return Mode12::Gate;
        if(!strcmp(m,"B")) return Mode12::Tail;
        if(!strcmp(m,"AB")) return Mode12::Hybrid;
        GGML_ABORT("Unknown factorial arm");
    }();
    return selected;
}
static bool tail12(const char *name){
    return !strcmp(name,"output.weight") || !strncmp(name,"blk.63.ffn_",11);
}
static int layout12(const ggml_tensor *w){
    const auto m=storage_mode();
    if(tail12(w->name)) return (m==Mode12::Tail || m==Mode12::Hybrid) ? 42 : 80;
    const bool gate=strstr(w->name,".ffn_gate.") || strstr(w->name,".ffn_up.");
    return gate && (m==Mode12::Gate || m==Mode12::Hybrid) ? 57 : 80;
}
static size_t storage_width(const ggml_tensor *w){return layout12(w)==42 ? 30 : 28;}

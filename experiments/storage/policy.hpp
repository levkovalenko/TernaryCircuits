// Fixed before measuring the new inputs. One immutable model on one worker.
enum class Mode12 { Pair, Dict, Owned, Hybrid, Cache };
static Mode12 storage_mode(){
    static const Mode12 selected=[](){
        auto name=std::getenv("TC_STORAGE");
        GGML_ASSERT(name);
        if(!strcmp(name,"pair")) return Mode12::Pair;
        if(!strcmp(name,"dict")) return Mode12::Dict;
        if(!strcmp(name,"owned")) return Mode12::Owned;
        if(!strcmp(name,"hybrid")) return Mode12::Hybrid;
        if(!strcmp(name,"cache")) return Mode12::Cache;
        GGML_ABORT("Unknown storage mode");
    }();
    return selected;
}
// The output head and the last FFN run on a single row in last-logit mode.
static bool tail12(const char *name){
    return !strcmp(name,"output.weight") || !strncmp(name,"blk.63.ffn_",11);
}
static int layout12(const ggml_tensor *w){
    auto m=storage_mode();
    if(m==Mode12::Pair) return 57;
    if(m==Mode12::Dict || m==Mode12::Owned) return 80;
    if(tail12(w->name)) return m==Mode12::Hybrid ? 42 : 80;
    if(strstr(w->name,".ffn_gate.") || strstr(w->name,".ffn_up.")) return 57;
    return 80;
}
static size_t storage_width(const ggml_tensor *w){return layout12(w)==42 ? 30 : 28;}

#include <dlfcn.h>
#include <sys/mman.h>
#include <algorithm>
#include <map>
#include <utility>
extern const std::vector<std::pair<std::string,ggml_tensor *>> &
llama_internal_get_tensor_map(const llama_model *);
static long long field(const char *file,const char *label) {
    std::ifstream in(file);
    std::string k,rest;
    while(in>>k){
        long long val;
        if(k==label && in>>val) return val;
        std::getline(in,rest);
    }
    return -1;
}
static void reset_peak(){
    // Linux mode 5 resets the maximum resident set of this process only.
    std::ofstream out("/proc/self/clear_refs");
    out<<"5\n";
    out.close();
    fprintf(stderr,"RESET,%d\n",out.good());
}
static void observe(const char *tag){
    fprintf(stderr,"MEM,%s,%lld,%lld,%lld,%lld,%lld,%lld\n",tag,
        field("/proc/self/status","VmSize:"),field("/proc/self/status","VmRSS:"),
        field("/proc/self/status","VmHWM:"),field("/proc/self/smaps_rollup","Rss:"),
        field("/proc/self/smaps_rollup","Pss:"),field("/proc/self/smaps_rollup","Anonymous:"));
    using Fn=void(*)(const char *);
    auto f=reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT,"tc_budgets"));
    if(f) f(tag);
}
static void sample(int run,int pos){
    fprintf(stderr,"STEP,%d,%d,%lld,%lld\n",run,pos,field("/proc/self/status","VmRSS:"),
            field("/proc/self/status","VmHWM:"));
}
static void inspect(const llama_model *m){
    std::vector<std::pair<uintptr_t,uintptr_t>> ranges;
    size_t bytes=0;
    for(const auto &[name,t]:llama_internal_get_tensor_map(m)){
        if(t->type!=GGML_TYPE_PTQ1_0 || name=="token_embd.weight") continue;
        size_t size=ggml_backend_buffer_get_alloc_size(t->buffer,t);
        auto a=uintptr_t(t->data);
        auto base=uintptr_t(ggml_backend_buffer_get_base(t->buffer));
        if(!a || a<base || size<ggml_nbytes(t) || a-base+size>ggml_backend_buffer_get_size(t->buffer))
            throw std::runtime_error("invalid GGML span");
        ranges.emplace_back(a,a+size);
        bytes+=size;
        fprintf(stderr,"SPAN,%s,%zu,%zu,%zu\n",name.c_str(),size_t(ggml_nbytes(t)),size,size_t(a%64));
    }
    if(ranges.size()!=401) throw std::runtime_error("projection count");
    std::sort(ranges.begin(),ranges.end());
    size_t page=sysconf(_SC_PAGESIZE),resident=0,reserved=0;
    uintptr_t end=0;
    for(auto [a,b]:ranges){
        if(a<end) throw std::runtime_error("overlap");
        auto left=std::max((end+page-1)/page,a/page);
        auto right=(b+page-1)/page;
        std::vector<unsigned char> flags(right-left);
        if(mincore(reinterpret_cast<void *>(left*page),flags.size()*page,flags.data()))
            throw std::runtime_error("mincore");
        for(auto f:flags) resident+=page*(f&1);
        reserved+=page*flags.size();
        end=b;
    }
    fprintf(stderr,"PAGES,%zu,%zu,%zu,%zu\n",page,bytes,reserved,resident);
}

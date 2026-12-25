// Wrap the existing timer flush. Only the dedicated timing pass writes node events.
#define flush_events write_timing
#include "../node_profile/trace.hpp"
#undef flush_events
#include "hooks.h"
#include <map>
#include <vector>
#include <cstdint>

bool record_inputs=false;
struct Capture {
    const ggml_tensor *input=nullptr;
    int rows=0;
    std::vector<uint8_t> fp32, q8;
};
static std::map<std::string,Capture> captured;
static void check(bool valid){
    if(!valid) std::abort();
}
static void append(std::vector<uint8_t> &v, const void *p, size_t n){
    auto src=static_cast<const uint8_t *>(p);
    v.insert(v.end(),src,src+n);
}
extern "C" void tc_input(const ggml_tensor *w, const ggml_tensor *x,
                         int k, int start, int n, int groups, const void *q){
    const std::string name=w->name;
    if(name=="output.weight" || name.find("ffn_down.")!=std::string::npos ||
       name.find("ssm_out.")!=std::string::npos || name.find("attn_output.")!=std::string::npos) return;
    check(k==0 && groups==40 && x->type==GGML_TYPE_F32 && x->ne[0]==5120 && x->ne[2]==1 && x->nb[0]==4);
    auto &dst=captured[name];
    if(start==0) check(!dst.input);
    if(!dst.input) dst.input=x;
    check(dst.input==x && dst.rows==start && n>0 && start+n<=x->ne[1]);
    dst.rows+=n;
    for(int j=0;j<n;j++)
        append(dst.fp32,static_cast<const uint8_t *>(x->data)+(start+j)*x->nb[1],5120*4);
    append(dst.q8,q,size_t(n)*groups*4*34);
}
static void flush_events(const std::string &prefix, int run, int pos){
    if(!record_inputs){
        write_timing(prefix,run,pos);
        return;
    }
    check(used_events>0 && !q8_ns && captured.size()==272);
    used_events=0;
    static std::ofstream out("out/edges.csv");
    if(!out.tellp()) out<<"run,pos,layer,family,rows,origin,consumer,same_node,same_fp32,same_q8,bytes\n";
    for(int layer=0;layer<64;layer++){
        auto compare=[&](const char *family,const char *first,const char *second){
            std::string stem="blk."+std::to_string(layer)+".";
            auto &a=captured.at(stem+first+".weight");
            auto &b=captured.at(stem+second+".weight");
            check(a.rows==a.input->ne[1] && b.rows==b.input->ne[1] && a.rows==b.rows);
            check(a.q8.size()==size_t(a.rows)*5440 && b.q8.size()==a.q8.size());
            check(a.fp32.size()==size_t(a.rows)*20480 && b.fp32.size()==a.fp32.size());
            out<<run<<','<<pos<<','<<layer<<','<<family<<','<<a.rows<<','<<first<<','<<second<<','
               <<(a.input==b.input)<<','<<(a.fp32==b.fp32)<<','<<(a.q8==b.q8)<<','<<a.q8.size()<<'\n';
        };
        compare("ffn","ffn_gate","ffn_up");
        if(layer%4==3){
            compare("attention","attn_q","attn_k");
            compare("attention","attn_q","attn_v");
        }else compare("linear","attn_qkv","attn_gate");
    }
    out.flush();
    check(bool(out));
    captured.clear();
}

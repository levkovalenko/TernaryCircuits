// Built inside the V71 repack translation unit. One pinned CPU worker.
#include "ops.h"
#include <time.h>
#include <vector>
extern "C" void ggml_vec_swiglu_f32(int,float *,const float *,const float *);
using Forward = void (*)(ggml_compute_params *,ggml_tensor *);
extern "C" int tc_flow(const ggml_cgraph *,int,ggml_compute_params *,Forward);

namespace flow {
using namespace tc17;
constexpr int D=5120, H=1024, F=17408, G=F/H, U=D/128, V=F/128, K=H/128;
enum Plan { FULL, GLU, PACK, STREAM };
static const char *names[]={"full","glu","pack","stream"};

struct Buffers {
    alignas(64) block_q8_0 in[128*4*U];
    alignas(64) float gate[128*H], up[128*H];
};
static Buffers work;
struct Capture {
    std::vector<block_q8_0> q;
    std::vector<float> z,rot,y;
    explicit Capture(int n):q(n*V*4),z(n*F),rot(n*F),y(n*D) {}
};

static int64_t stamp(clockid_t clock){
    timespec t;
    GGML_ASSERT(!clock_gettime(clock,&t));
    return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
}

// A stripe is 32 Seven42 tiles (512 outputs). A Hadamard block needs two.
// Keep the full leading dimension of the packed model for each input group.
static void project(const Seven42 *w,int first,const block_q8_0 *q,
                    float *dst,int n,bool rev){
    auto &s=scratch66();
    constexpr int nt=F/16, tiles=H/16;
    float *out[128];
    for(int b=0;b<n;b++) out[b]=dst+b*H;
    if(rev){
        for(int r=0;r<tiles;r+=32){
            for(int g=0;g<U;g++) for(int j=0;j<32;j++)
                update67<4,true,1>(w[g*nt+first+r+j],s.inputs[g],s.accum[j],n,g==0);
            for(int b=0;b<n;b++) for(int j=0;j<32;j++)
                _mm512_storeu_ps(out[b]+16*(r+j),s.accum[j][b]);
        }
    }else{
        std::fill_n(dst,n*H,0.f);
        for(int g=0;g<U;g++){
            auto *tile=w+g*nt+first;
            if(n==1) seven42<1>(tile,tiles,q+4*g,4*U,out);
            else fused46<2>(tile,tiles,q+4*g,4*U,out,n);
        }
    }
}

// Reduce [base,base+ng) in increasing order. Never restart at a block boundary.
static void down(const Seven42 *w,int base,int ng,const block_q8_0 *q,
                 float **out,int n,bool rev){
    constexpr int nt=D/16;
    if(rev && ng==V){
        tensor67<4,true,1,32>(w,D,V,q,out,n);
    }else if(rev){
        auto &s=scratch66();
        GGML_ASSERT(ng==K);
        for(int g=0;g<K;g++) prepare66<true>(s.inputs[U+g],q+4*g,4*ng,n);
        for(int r=0;r<nt;r+=32){
            if(base) for(int b=0;b<n;b++) for(int j=0;j<32;j++)
                s.accum[j][b]=_mm512_loadu_ps(out[b]+16*(r+j));
            for(int g=0;g<ng;g++) for(int j=0;j<32;j++)
                update67<4,true,1>(w[(base+g)*nt+r+j],s.inputs[U+g],s.accum[j],n,base+g==0);
            for(int b=0;b<n;b++) for(int j=0;j<32;j++)
                _mm512_storeu_ps(out[b]+16*(r+j),s.accum[j][b]);
        }
    }else{
        if(!base) for(int b=0;b<n;b++) std::fill_n(out[b],D,0.f);
        for(int g=0;g<ng;g++){
            auto *tile=w+(base+g)*nt;
            if(n==1) seven42<1>(tile,nt,q+4*g,4*ng,out);
            else fused46<2>(tile,nt,q+4*g,4*ng,out,n);
        }
    }
}

struct Chain {
    ggml_tensor **t;
    ggml_compute_params *p;
    Forward forward;
    int n;
    bool rev;

    bool valid() const {
        const ggml_op ops[]={GGML_OP_MUL_MAT,GGML_OP_MUL_MAT,GGML_OP_GLU,GGML_OP_MUL,
                             GGML_OP_RESHAPE,GGML_OP_MUL_MAT,GGML_OP_RESHAPE,GGML_OP_MUL_MAT};
        for(int i=0;i<8;i++){
            if(t[i]->op!=ops[i] || t[i]->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t[i]) ||
               ggml_nelements(t[i])!=int64_t(i==7?D:F)*n) return false;
            if(i!=4 && i!=6 && !(t[i]->flags&GGML_TENSOR_FLAG_COMPUTE)) return false;
            if(i!=7 && (t[i]->flags&GGML_TENSOR_FLAG_OUTPUT)) return false;
        }
        auto *x=t[0]->src[1], *sign=t[3]->src[1];
        if(!x || !sign || x!=t[1]->src[1] || !ggml_is_contiguous(x) || !ggml_is_contiguous(sign) ||
           x->type!=GGML_TYPE_F32 || x->ne[0]!=D || ggml_nelements(x)!=D*n ||
           sign->type!=GGML_TYPE_F32 || ggml_nelements(sign)!=F || sign->ne[0]!=F) return false;
        for(int i:{0,1,7}){
            auto *w=t[i]->src[0];
            if(w->type!=GGML_TYPE_PTQ1_0 || w->ne[0]!=(i==7?F:D) || w->ne[1]!=(i==7?D:F) ||
               t[i]->ne[0]!=w->ne[1] || t[i]->ne[1]!=n || select39(w->ne[1],w->ne[0]/128)!=SEVEN42)
                return false;
        }
        return t[2]->src[0]==t[0] && t[2]->src[1]==t[1] && ggml_get_glu_op(t[2])==GGML_GLU_OP_SWIGLU &&
            !ggml_get_op_params_i32(t[2],1) && t[3]->src[0]==t[2] && t[4]->src[0]==t[3] &&
            t[5]->src[1]==t[4] && t[6]->src[0]==t[5] && t[7]->src[1]==t[6] &&
            t[4]->ne[0]==H && t[5]->ne[0]==H && t[5]->src[0]->ne[0]==H &&
            ggml_get_op_params_i32(t[5],1)==GGML_HINT_SRC0_IS_HADAMARD;
    }
    void tail(Capture *c) const {
        if(c) memcpy(c->z.data(),t[2]->data,4*F*n);
        forward(p,t[3]);
        forward(p,t[5]);
        if(c){
            memcpy(c->rot.data(),t[5]->data,4*F*n);
            tc_capture=c->q.data();
        }
        forward(p,t[7]);
        tc_capture=nullptr;
    }

    void execute(Plan mode,Capture *c=nullptr) const {
        if(mode==FULL){
            for(int i=0;i<3;i++) forward(p,t[i]);
            tail(c);
        }else{
            tiled(mode,c);
            if(mode==GLU) tail(c);
        }
        if(c) memcpy(c->y.data(),t[7]->data,4*D*n);
    }

    void tiled(Plan mode,Capture *c) const {
        auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        auto weight=[&](int i){return static_cast<const Seven42 *>(t[i]->src[0]->data);};
        auto *x=static_cast<const float *>(t[0]->src[1]->data);
        auto *sign=static_cast<const float *>(t[3]->src[1]->data);
        auto *q=static_cast<block_q8_0 *>(p->wdata);
        // Consume the whole input before any writes to recycled graph tensors.
        for(int b=0;b<n;b++) quant(x+b*D,work.in+b*4*U,D);
        if(rev) for(int g=0;g<U;g++)
            prepare66<true>(scratch66().inputs[g],work.in+4*g,4*U,n);
        int width=rev?n:std::min(n,32);
        const int stride=mode==STREAM?K:V;
        GGML_ASSERT(mode==GLU || p->wsize>=sizeof(*q)*4*width*stride);
        for(int b0=0;b0<n;b0+=width){
            int nb=std::min(width,n-b0);
            float *out[128];
            for(int b=0;b<nb;b++) out[b]=static_cast<float *>(t[7]->data)+D*(b0+b);
            ggml_tensor src=*t[4], dst=*t[5];
            src.data=work.gate;
            dst.data=work.up;
            dst.src[1]=&src;
            for(auto *v:{&src,&dst}){
                v->ne[1]=nb; v->ne[2]=v->ne[3]=1;
                v->nb[2]=v->nb[3]=nb*H*sizeof(float);
            }
            for(int k=0;k<G;k++){
                project(weight(0),k*H/16,work.in+b0*4*U,work.gate,nb,rev);
                project(weight(1),k*H/16,work.in+b0*4*U,work.up,nb,rev);
                for(int b=0;b<nb;b++){
                    const int off=(b0+b)*F+k*H;
                    auto *a=work.gate+b*H;
                    auto *z=mode==GLU?static_cast<float *>(t[2]->data)+off:a;
                    ggml_vec_swiglu_f32(H,z,a,work.up+b*H);
                    if(mode!=GLU){
                        if(c) memcpy(c->z.data()+off,z,4*H);
                        for(int j=0;j<H;j++) a[j]*=sign[k*H+j];
                    }
                }
                if(mode==GLU) continue;
                ggml_compute_forward_fwht(p,&dst);
                for(int b=0;b<nb;b++){
                    auto *v=work.up+b*H;
                    auto *packed=q+4*(b*stride+(mode==STREAM?0:k*K));
                    quant(v,packed,H);
                    if(c){
                        memcpy(c->rot.data()+(b0+b)*F+k*H,v,4*H);
                        memcpy(c->q.data()+4*((b0+b)*V+k*K),packed,sizeof(*q)*4*K);
                    }
                }
                if(mode==STREAM) down(weight(7),k*K,K,q,out,nb,rev);
            }
            if(mode==PACK) down(weight(7),0,V,q,out,nb,rev);
        }
    }
};
#include "probe.hpp"
} // namespace flow

extern "C" int tc_flow(const ggml_cgraph *graph,int pos,ggml_compute_params *p,Forward forward){
    using namespace flow;
    const auto *mode=std::getenv("TC_FFN");
    if(!mode || !std::strcmp(mode,"full") || pos+8>graph->n_nodes) return 0;
    auto **t=graph->nodes+pos;
    int n=int(t[0]->ne[1]);
    if(n<1 || n>128 || (n>1 && n%2)) return 0;
    bool rev=std::strcmp(pick71(F,U,n),"rev4")==0;
    if(n!=1 && (std::strcmp(pick71(F,U,n),pick71(D,V,n)) ||
        (rev && n%4) || (!rev && std::strcmp(pick71(F,U,n),"pad2")))) return 0;
    Chain chain{t,p,forward,n,rev};
    if(!chain.valid()){
        if(!std::strcmp(mode,"probe") && !std::strcmp(t[0]->name,"ffn_gate-0"))
            for(int j=0;j<8;j++) fprintf(stderr,"shape %d %s %s %lld %lld %d\n",j,ggml_op_name(t[j]->op),t[j]->name,(long long)t[j]->ne[0],(long long)t[j]->ne[1],t[j]->flags);
        return 0;
    }
    // Do not elide any value needed by a later consumer outside this subgraph.
    for(int j=pos+8;j<graph->n_nodes;j++){
        auto *node=graph->nodes[j];
        for(auto *v:node->src){
            if(!v) break;
            for(int z=0;z<7;z++) if(v==t[z]) return 0;
        }
    }
    if(!std::strcmp(mode,"probe")) return probe(chain);
    for(int m=GLU;m<=STREAM;m++) if(!std::strcmp(mode,names[m])){
        chain.execute(Plan(m));
        static int count=0;
        if(++count==64){fprintf(stderr,"FLOW,batch,%s,%d\n",mode,n); count=0;}
        return 7;
    }
    GGML_ABORT("Unknown FFN plan");
}

// Included inside PrismML's ggml-cpu/repack.cpp. CPU-only, one mode per process.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <numeric>
#include <chrono>

namespace tc17 {
enum Mode { STOCK, PQ, CIRCUIT, VNNI, PAIR };
static Mode mode() {
    static const Mode selected = [] {
        const char * s = std::getenv("TC17");
        if (!s || !strcmp(s,"stock")) return STOCK;
        if (!strcmp(s,"pq")) return PQ;
        if (!strcmp(s,"circuit")) return CIRCUIT;
        if (!strcmp(s,"vnni")) return VNNI;
        if (!strcmp(s,"pair")) return PAIR;
        GGML_ABORT("Unknown TC17 mode");
    }();
    return selected;
}
static bool accept(const ggml_tensor * w) {
    return w->type == GGML_TYPE_PTQ1_0 && mode() != STOCK &&
        ggml_n_dims(w) == 2 && w->ne[0]%128 == 0 && w->ne[1]%16 == 0;
}
static size_t allocation(ggml_backend_buffer_type_t, const ggml_tensor * w) {
    return accept(w) ? size_t(ggml_nelements(w)/128)*34 : ggml_nbytes(w);
}
static ggml_tensor shadow(const ggml_tensor * w) {
    ggml_tensor t = *w;
    t.type = GGML_TYPE_PQ2_0;
    t.nb[0] = 34;
    t.nb[1] = 34*(t.ne[0]/128);
    t.nb[2] = t.nb[3] = t.nb[1]*t.ne[1];
    return t;
}
static void unpack(const uint8_t * src, uint8_t * u) {
    for (int j=0, p=1; j<5; ++j, p*=3) {
        for (int i=0; i<16; ++i) u[j*16+i] = (uint8_t(src[i]*p)*3)>>8;
        for (int i=0; i<8; ++i) u[80+j*8+i] = (uint8_t(src[16+i]*p)*3)>>8;
        if (j<4) for (int i=0; i<2; ++i) u[120+j*2+i] = (uint8_t(src[24+i]*p)*3)>>8;
    }
}
// 16 rows per tile. Four 8-trit symbols or four 5-trit and two 6-trit
// symbols fit in 8 bytes per Q8_0 subdot in either representation.
struct Tile {
    uint16_t scale[16];
    uint8_t code[512];
};
static_assert(sizeof(Tile)==544);
static inline bool wide(int rows) { return rows>=6144; }
template<int K> static inline int tag(const uint8_t * u) {
    int index=0;
    for (int j=K-1; j>=0; --j) index=3*index+u[j];
    return index;
}
static inline void put(uint8_t * p, uint16_t x) { memcpy(p,&x,2); }
static inline uint16_t get(const uint8_t * p) { uint16_t x; memcpy(&x,p,2); return x; }
static inline void encode(uint8_t * p, const uint8_t * u, int lane, bool big) {
    if (big) {
        for (int k=0;k<4;++k) put(p+32*k+2*lane,tag<8>(u+8*k));
    } else {
        for (int k=0;k<4;++k) p[16*k+lane]=tag<5>(u+5*k);
        for (int k=0;k<2;++k) put(p+64+32*k+2*lane,tag<6>(u+20+6*k));
    }
}
static inline void verify(const uint8_t * p, const uint8_t * u, int lane, bool big) {
    int pos=0;
    for (int k=0;k<(big?4:6);++k) {
        int n=big?8:(k<4?5:6);
        int x=big?get(p+32*k+2*lane):(k<4?p[16*k+lane]:get(p+64+32*(k-4)+2*lane));
        for (int j=0;j<n;++j,x/=3) GGML_ASSERT(x%3 == u[pos++]);
        GGML_ASSERT(x==0);
    }
}
// Emit both signs, compute only one direction. The middle third is kept.
template<int K> static inline void table(int * t,const int8_t * x) {
    constexpr int len=K==8?6561:(K==6?729:243);
    int * c=t+len/2;
    c[0]=0;
    for(int k=0,d=1;k<K;++k,d*=3) {
        int a=x[k];
        c[d]=a; c[-d]=-a;
        for(int i=1;i<=d/2;++i) {
            int p=a+c[i], m=a-c[i];
            c[d+i]=p; c[-d-i]=-p; c[d-i]=m; c[-d+i]=-m;
        }
    }
}
template<bool Big> static inline __m512i lookup(const uint8_t * p, const int * t) {
    __m512i z[4];
    for(int j=0;j<4;++j) {
        __m512i idx=Big?_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(p+32*j))):
                         _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(p+16*j)));
        z[j]=_mm512_i32gather_epi32(idx,t+j*(Big?6561:243),4);
    }
    if (!Big) for(int j=0;j<2;++j) {
        auto idx=_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(p+64+32*j)));
        z[j]=_mm512_add_epi32(z[j],_mm512_i32gather_epi32(idx,t+972+j*729,4));
    }
    return _mm512_add_epi32(_mm512_add_epi32(z[0],z[1]),_mm512_add_epi32(z[2],z[3]));
}
template<bool Big> static void graph(const Tile * tiles,const block_q8_0 * a,float * y,int first,int end) {
    constexpr int stride=Big?26244:2430;
    alignas(64) int t[4*stride];
    for(int h=0;h<4;++h) {
        int * p=t+stride*h;
        if (Big) for(int j=0;j<4;++j) table<8>(p+6561*j,a[h].qs+8*j);
        else {
            for(int j=0;j<4;++j) table<5>(p+243*j,a[h].qs+5*j);
            for(int j=0;j<2;++j) table<6>(p+972+729*j,a[h].qs+20+6*j);
        }
    }
    for (int r=first;r<end;++r) {
        __m512 v=_mm512_setzero_ps();
        for(int h=0;h<4;++h) {
            auto sum=lookup<Big>(tiles[r].code+128*h,t+stride*h);
            v=_mm512_fmadd_ps(_mm512_cvtepi32_ps(sum),_mm512_set1_ps(_cvtsh_ss(a[h].d)),v);
        }
        auto scale=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)tiles[r].scale));
        _mm512_storeu_ps(y+16*r,_mm512_fmadd_ps(v,scale,_mm512_loadu_ps(y+16*r)));
    }
}
static void planes(const Tile * tiles,const block_q8_0 * a,float * y,int first,int end) {
    __m512i bias[4]; __m512 mul[4];
    for(int h=0;h<4;++h) {
        int f=1<<(2*h);
        bias[h]=_mm512_set1_epi32(-f*std::accumulate(a[h].qs,a[h].qs+32,0));
        mul[h]=_mm512_set1_ps(_cvtsh_ss(a[h].d)/f);
    }
    for(int r=first;r<end;++r) {
        __m512i z[4]={bias[0],bias[1],bias[2],bias[3]};
        #pragma GCC unroll 8
        for(int k=0;k<8;++k) {
            auto v=_mm512_loadu_si512(tiles[r].code+64*k);
            #pragma GCC unroll 4
            for(int h=0;h<4;++h) {
                auto q=_mm512_broadcastd_epi32(_mm_loadu_si32(a[h].qs+4*k));
                z[h]=_mm512_dpbusd_epi32(z[h],v&_mm512_set1_epi8(3<<(2*h)),q);
            }
        }
        __m512 dot=_mm512_mul_ps(_mm512_cvtepi32_ps(z[0]),mul[0]);
        for(int h=1;h<4;++h) dot=_mm512_fmadd_ps(_mm512_cvtepi32_ps(z[h]),mul[h],dot);
        auto scale=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)tiles[r].scale));
        _mm512_storeu_ps(y+16*r,_mm512_fmadd_ps(dot,scale,_mm512_loadu_ps(y+16*r)));
    }
}
#ifndef TC17_KERNEL_TEST
struct Trait final : ggml::cpu::repack::tensor_traits_base {
    ggml::cpu::repack::tensor_traits<block_pq2_0,8,4,GGML_TYPE_Q8_0> stock;
    bool work_size(int, const ggml_tensor * op,size_t & size) override {
        GGML_ASSERT(op->op==GGML_OP_MUL_MAT);
        size=ggml_row_size(GGML_TYPE_Q8_0,ggml_nelements(op->src[1]));
        return true;
    }
    // In the diagnostic model the two halves share an activation and CPU.
    // Balance the half assigned to each kernel, then alternate execution order.
    static int pq_half(const ggml_tensor * w) {
        uint32_t v=0;
        for(const char * p=w->name;*p;++p) v=33*v+uint8_t(*p);
        return (v^(v>>5))&1;
    }
    static ggml_tensor half(const ggml_tensor * t, int which) {
        GGML_ASSERT(t->ne[1]%32==0);
        auto part=*t;
        part.ne[1]/=2;
        part.nb[2]=part.nb[3]=part.nb[1]*part.ne[1];
        part.data=static_cast<uint8_t *>(t->data)+which*size_t(part.ne[1])*(part.ne[0]/128)*34;
        return part;
    }
    int repack(ggml_tensor * t,const void * data,size_t bytes) override {
        if(mode()!=PAIR) return pack(t,data,bytes,mode());
        for(int i=0;i<2;++i) {
            auto part=half(t,i);
            GGML_ASSERT(pack(&part,static_cast<const uint8_t *>(data)+i*bytes/2,
                             bytes/2,i==pq_half(t)?PQ:VNNI)==0);
        }
        return 0;
    }
    int pack(ggml_tensor * t,const void * data,size_t bytes,Mode kind) {
        const int rows=t->ne[1], groups=t->ne[0]/128;
        GGML_ASSERT(bytes==size_t(rows)*groups*28 && rows%16==0);
        const auto * src=static_cast<const uint8_t *>(data);
        auto * dest=static_cast<Tile *>(t->data);
        std::vector<block_pq2_0> pq;
        if(kind==PQ) pq.resize(size_t(rows)*groups);
        int64_t nonzero=0, active=0;
        for(int b=0;b<rows;b+=16) for(int g=0;g<groups;++g) {
            Tile & tile=dest[(size_t(g)*rows+b)/16];
            for(int j=0;j<16;++j) {
                size_t id=size_t(b+j)*groups+g;
                const uint8_t * p=src+id*28;
                alignas(64) uint8_t u[128];
                unpack(p,u);
                if(kind==PQ) {
                    memcpy(&pq[id].d,p+26,2);
                    for(int i=0;i<32;++i) {
                        auto v=u+4*i;
                        pq[id].qs[i]=v[0]+4*v[1]+16*v[2]+64*v[3];
                    }
                    continue;
                }
                memcpy(&tile.scale[j],p+26,2);
                if(kind==CIRCUIT) {
                    for(int h=0;h<4;++h) {
                        int n=0;
                        for(int k=0;k<32;++k) n+=u[32*h+k]!=1;
                        nonzero+=n;
                        active+=n!=0;
                        encode(tile.code+128*h,u+32*h,j,wide(rows));
                        verify(tile.code+128*h,u+32*h,j,wide(rows));
                    }
                } else {
                    for(int i=0;i<32;++i) tile.code[(i/4)*64+4*j+i%4]=
                          u[i]+4*u[i+32]+16*u[i+64]+64*u[i+96];
                }
            }
        }
        if(kind==PQ) {
            auto tmp=shadow(t);
            return static_cast<ggml::cpu::repack::tensor_traits_base &>(stock).repack(&tmp,pq.data(),pq.size()*sizeof(block_pq2_0));
        }
        if(kind==CIRCUIT) fprintf(stderr,"TCROW,%s,%d,%d,%lld,%lld,%d\n",
            t->name,rows,groups,(long long)nonzero,(long long)active,wide(rows)?8:6);
        return 0;
    }
    bool compute_forward(ggml_compute_params * params,ggml_tensor * op) override {
        if(mode()!=PAIR) return apply(params,op,mode());
        auto x=op->src[1], w=op->src[0];
        GGML_ASSERT(params->nth==1 && x->ne[3]==1 && x->ne[2]==1 && op->nb[0]==4);
        static thread_local int sequence=0;
        const int call=sequence++;
        for(int j=0;j<x->ne[1];++j) {
            auto in=*x;
            in.ne[1]=1;
            in.nb[2]=in.nb[3]=in.nb[1];
            in.data=static_cast<char *>(x->data)+j*x->nb[1];
            long long ns[2]={};
            for(int k=0;k<2;++k) {
                int variant=(call+j+k)%2;
                int which=variant^pq_half(w);
                auto part=half(w,which);
                auto dst=*op;
                dst.src[0]=&part; dst.src[1]=&in;
                dst.ne[0]/=2;
                dst.ne[1]=1;
                dst.nb[1]=dst.nb[2]=dst.nb[3]=dst.ne[0]*4;
                dst.data=static_cast<char *>(op->data)+j*op->nb[1]+which*dst.nb[1];
                auto start=std::chrono::steady_clock::now();
                GGML_ASSERT(apply(params,&dst,variant==0?PQ:VNNI));
                ns[variant]=std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now()-start).count();
            }
            if(x->ne[1]==1) fprintf(stderr,"TCPAIR,%d,%s,%d,%lld,%lld\n",
                                    call,w->name,pq_half(w),ns[0],ns[1]);
        }
        return true;
    }
    bool apply(ggml_compute_params * params,ggml_tensor * op,Mode kind) {
        auto w=op->src[0],x=op->src[1];
        GGML_ASSERT(op->op==GGML_OP_MUL_MAT && x->type==GGML_TYPE_F32);
        if(kind==PQ) {
            auto tmp=shadow(w);
            auto copy=*op;
            copy.src[0]=&tmp;
            return static_cast<ggml::cpu::repack::tensor_traits_base &>(stock).compute_forward(params,&copy);
        }
        GGML_ASSERT(x->ne[3]==1 && x->nb[0]==4 && op->nb[0]==4 && x->ne[0]==w->ne[0]);
        int rows=w->ne[1], nt=rows/16, groups=w->ne[0]/128;
        int first=nt*params->ith/params->nth, end=nt*(params->ith+1)/params->nth;
        if (first==end) return true;
        const auto * a=static_cast<const Tile *>(w->data);
        thread_local std::vector<block_q8_0> q;
        q.resize(4*groups);
        auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        for(int k=0;k<x->ne[2];++k) for(int j=0;j<x->ne[1];++j) {
            auto * in=(const float *)((const char *)x->data+j*x->nb[1]+k*x->nb[2]);
            float * y=(float *)((char *)op->data+j*op->nb[1]+k*op->nb[2]);
            quant(in,q.data(),x->ne[0]);
            std::fill(y+16*first,y+16*end,0.0f);
            for(int g=0;g<groups;++g) {
                auto p=a+g*nt;
                if(kind==VNNI) planes(p,q.data()+4*g,y,first,end);
                else if(wide(rows)) graph<true>(p,q.data()+4*g,y,first,end);
                else graph<false>(p,q.data()+4*g,y,first,end);
            }
        }
        return true;
    }
};
#endif
} // namespace tc17

// Fixed 128 input columns, 32 output rows per consumer, 1 or 32 positions.
#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <immintrin.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sys/resource.h>
#include <time.h>
#include <vector>
#include "../v42/seven.hpp"
#include "cache/finish.hpp"
#include "cache/kernel42.hpp"
#include "../v46/wide.hpp"
#include "cache/fused.hpp"

static std::ofstream certificate;
constexpr int R=32, Max=3*R;
enum Method { V42, Q8_ONCE, LUT_SEP, LUT_ONCE, DAG_SEP, DAG_ONCE, COUNT };
const char *names[]={"v42","q8","lut_sep","lut_once","dag_sep","dag_once"};
static auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;

template<int N> struct alignas(2*N) Lane {
    int16_t v[N];
    Lane operator+(const Lane &other) const {
        Lane out;
        for(int i=0;i<N;i++) out.v[i]=v[i]+other.v[i];
        return out;
    }
    Lane signed_by(int index) const {
        Lane out;
        int mask=-(index<0);
        for(int i=0;i<N;i++) out.v[i]=(v[i]^mask)-mask;
        return out;
    }
};

struct Program {
    int16_t n;
    std::vector<int16_t> refs;
    void read(std::istream &in,int size) {
        in.read((char*)&n,2);
        assert(in && n>0 && n<32735);
        refs.resize(2*n+size);
        in.read((char*)refs.data(),refs.size()*2);
        assert(in);
        for(int i=0;i<int(refs.size());i++)
            assert(std::abs(int(refs[i]))<=32+std::min(int(n),i/2));
    }
};

struct Block {
    uint8_t m;
    int8_t w[Max][128], codes[Max][4][8];
    uint16_t scale[Max];
    Seven42 tile[Max/16];
    Program sep[4][3], joint[4];
    int max_sep=0,max_joint=0;
    int rows() const { return R*m; }
    void read(std::istream &in) {
        in.read((char*)&m,1);
        assert(in && (m==2 || m==3));
        in.read((char*)w,128*rows());
        in.read((char*)scale,2*rows());
        in.read((char*)codes,32*rows());
        assert(in);
        for(int r=0;r<rows();r++) {
            uint8_t u[128];
            for(int j=0;j<128;j++) {
                assert(std::abs(int(w[r][j]))<=1);
                u[j]=w[r][j]+1;
            }
            tile[r/16].scale[r%16]=scale[r];
            encode42(tile[r/16],r%16,u);
            for(auto &group:codes[r]) for(int k:group) assert(std::abs(k)<=40);
        }
        for(int i=0;i<rows()/16;i++) {
            __m512i planes[8];
            expand42(tile[i],planes);
            uint8_t bytes[8][64];
            std::memcpy(bytes,planes,sizeof bytes);
            for(int j=0;j<16;j++) for(int k=0;k<128;k++) {
                int code=bytes[k%32/4][4*j+k%4];
                assert(((code>>(2*(k/32)))&3)-1==w[16*i+j][k]);
            }
        }
        for(auto &group:sep) for(int i=0;i<m;i++) {
            group[i].read(in,R);
            max_sep=std::max(max_sep,int(group[i].n));
        }
        for(auto &p:joint) {
            p.read(in,rows());
            max_joint=std::max(max_joint,int(p.n));
        }
    }
};

template<int N> struct Work {
    using L=Lane<N>;
    alignas(64) block_q8_0 q[N*4];
    alignas(64) float x[N][128], y[N][Max];
    L partial[4][Max];
    std::vector<L> wires;
    void pack() {
        for(int b=0;b<N;b++) quant(x[b],q+4*b,128);
    }
    void prepare(int h,L *a) const {
        a[0]=L{};
        for(int j=0;j<32;j++)
            for(int b=0;b<N;b++) a[j+1].v[b]=q[4*b+h].qs[j];
    }
    static void execute(const Program &p,L *a,L *out,int n) {
        const auto *code=p.refs.data();
        auto get=[&](int k) { return a[std::abs(k)].signed_by(k); };
        for(int j=0;j<p.n;j++) a[33+j]=get(code[2*j])+get(code[2*j+1]);
        for(int j=0;j<n;j++) out[j]=get(code[2*p.n+j]);
    }
    static void dictionary(const Block &block,int h,int first,int n,L *a,L *out) {
        // a[1..32] = packed activation. 8 tables, 0 + 40 canonical quartets each.
        auto *table=a+33;
        for(int g=0;g<8;g++) {
            auto *t=table+41*g;
            t[0]=L{};
            for(int j=0,power=1;j<4;j++,power*=3) {
                t[power]=a[1+4*g+j];
                for(int d=1;d<=power/2;d++) {
                    t[power+d]=t[power]+t[d];
                    t[power-d]=t[power]+t[d].signed_by(-1);
                }
            }
        }
        for(int i=0;i<n;i++) {
            auto term=[&](int g) {
                int k=block.codes[first+i][h][g];
                return table[41*g+std::abs(k)].signed_by(k);
            };
            auto sum=term(0);
            for(int g=1;g<8;g++) sum=sum+term(g);
            out[i]=sum;
        }
    }
    void reduce(const Block &block) {
        for(int r=0;r<block.rows();r++) {
            for(int b=0;b<N;b++) {
                float t=partial[0][r].v[b]*_cvtsh_ss(q[4*b].d);
                for(int h=1;h<4;h++) t=std::fma(float(partial[h][r].v[b]),_cvtsh_ss(q[4*b+h].d),t);
                y[b][r]=std::fma(t,_cvtsh_ss(block.scale[r]),0.f);
            }
        }
    }
    __attribute__((noinline)) void apply(const Block &block,Method method) {
        pack();
        if(method<=Q8_ONCE) {
            for(int i=0;i<block.m;i++) {
                if(i && method==V42) pack();
                float *out[N];
                for(int b=0;b<N;b++) {
                    out[b]=y[b]+R*i;
                    std::fill_n(out[b],R,0.f);
                }
                auto tile=block.tile+(R/16)*i;
                if constexpr(N==1) seven42<1>(tile,R/16,q,4,out);
                else fused46<2>(tile,R/16,q,4,out,N);
            }
            return;
        }
        const bool shared=method==LUT_ONCE || method==DAG_ONCE;
        auto *a=wires.data();
        for(int h=0;h<4;h++) {
            prepare(h,a);
            int n=shared?block.rows():R;
            for(int i=0;i<(shared?1:block.m);i++) {
                auto *out=partial[h]+i*R;
                if(method==DAG_SEP || method==DAG_ONCE)
                    execute(shared?block.joint[h]:block.sep[h][i],a,out,n);
                else dictionary(block,h,i*R,n,a,out);
            }
        }
        reduce(block);
    }
    void fill(uint32_t seed,int pattern) {
        for(auto &row:x) for(int j=0;j<128;j++) {
            seed^=seed<<13; seed^=seed>>17; seed^=seed<<5;
            float rnd=(int(seed&65535)-32768)/32768.f;
            row[j]=pattern==0 ? 0.f : pattern==1 ? (j%2 ? 127.f : -127.f) :
                   pattern==2 ? (j%32==0 ? 1.f : 0.f) : std::ldexp(rnd,(j/32)*3-5);
        }
    }
    // The integer oracle uses unpacked signs and four separate Q8 scales.
    void check(const Block &block) {
        float ref[N][Max];
        apply(block,V42);
        for(int b=0;b<N;b++) std::copy_n(y[b],block.rows(),ref[b]);
        for(int m=Q8_ONCE;m<COUNT;m++) {
            apply(block,Method(m));
            for(int b=0;b<N;b++) for(int r=0;r<block.rows();r++) {
                if(m>Q8_ONCE) for(int h=0;h<4;h++) {
                    int s=0;
                    for(int j=0;j<32;j++) s+=block.w[r][h*32+j]*q[4*b+h].qs[j];
                    assert(s==partial[h][r].v[b]);
                }
                assert(std::isfinite(y[b][r]) && !std::memcmp(&y[b][r],&ref[b][r],4));
            }
        }
        // Identical outputs for all six paths, integer values from the joint DAG.
        certificate.write((char*)q,sizeof q);
        for(int h=0;h<4;h++) certificate.write((char*)partial[h],block.rows()*N*2);
        for(int b=0;b<N;b++) certificate.write((char*)y[b],block.rows()*4);
        assert(certificate);
    }
};

static int64_t stamp(clockid_t clock) {
    timespec t{};
    assert(clock_gettime(clock,&t)==0);
    return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
}

template<int N> void run(const Block &block,int id,bool measure) {
    Work<N> w;
    w.wires.resize(33+std::max({8*41,block.max_sep,block.max_joint}));
    for(int pattern=0;pattern<7;pattern++) {
        w.fill(12345+id*71+pattern*17+N,pattern);
        w.check(block);
    }

    constexpr int loops=N==1 ? 2048 : 192;
    for(int round=0;round<12;round++) {
        unsigned seed=20260817+id*10007+N*127+round;
        w.fill(seed,3);
        w.check(block);
        if(!measure) continue;
        for(int slot=0;slot<COUNT;slot++) {
            auto m=Method((round+(round<COUNT?slot:COUNT-1-slot))%COUNT);
            for(int j=0;j<16;j++) w.apply(block,m);
            auto t=stamp(CLOCK_THREAD_CPUTIME_ID),begin=stamp(CLOCK_MONOTONIC);
            for(int j=0;j<loops;j++) {
                w.apply(block,m);
                asm volatile("" ::: "memory");
            }
            auto elapsed=stamp(CLOCK_MONOTONIC)-begin;
            auto cpu=stamp(CLOCK_THREAD_CPUTIME_ID)-t;
            printf("%d,%d,%d,%d,%s,%u,%d,%lld,%lld\n",id,N,round,slot,names[m],seed,loops,
                   (long long)elapsed,(long long)cpu);
        }
    }
}

int main(int argc,char **argv) {
    assert(argc==2);
    bool measure=std::strcmp(argv[1],"time")==0;
    assert(measure || !std::strcmp(argv[1],"check"));
    std::ifstream in("cache/programs.bin",std::ios::binary);
    assert(in);
    certificate.open("cache/certificate.bin",std::ios::binary);
    if(measure) puts("id,n,round,slot,method,seed,loops,wall_ns,thread_ns");
    for(int id=0;id<16;id++) {
        Block block;
        block.read(in);
        run<1>(block,id,measure);
        run<32>(block,id,measure);
        fflush(stdout);
    }
    assert(in.peek()==EOF);
    certificate.close();
    assert(certificate);
    rusage r;
    assert(getrusage(RUSAGE_SELF,&r)==0);
    fprintf(stderr,"verified 16 blocks x 2 shapes x %d inputs, peak RSS %ld KiB, major faults %ld\n",
            19,r.ru_maxrss,r.ru_majflt);
}

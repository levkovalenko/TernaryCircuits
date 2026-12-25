#pragma once
#include "../v59/harness.hpp"

// Two register tables: 32 raw inputs, 31 signed pairs and a zero.
struct Plan {
    uint8_t a[32]{},b[32]{};
    uint32_t minus=0;
    uint8_t width[2]{};
    vector<uint8_t> slots;
};
struct Stats { long direct=0,shared=0,adds=0,terms=0,width=0,bytes=0; };
static int pop(uint64_t mask){return __builtin_popcountll(mask);}
static Plan synth(const Group &weights,int h,int pressure,Stats &stats){
    Plan plan;
    uint64_t active[32]{},negative[32]{};
    int left[64]{};
    for(int r=0;r<64;r++){
        uint8_t u[128];
        unpack(weights.bytes[r],u);
        for(int j=0;j<32;j++){
            int t=u[j+32*h]-1;
            if(t){
                active[j]|=1ULL<<r;
                if(t<0) negative[j]|=1ULL<<r;
                ++left[r];
            }
        }
        stats.direct+=max(0,left[r]-1);
    }
    vector<uint8_t> terms[64];
    int n=0;
    for(;n<31;n++){
        uint64_t bottleneck=0;
        for(int start:{0,32}){
            int m=*max_element(left+start,left+start+32);
            for(int r=start;r<start+32;r++) if(left[r]==m) bottleneck|=1ULL<<r;
        }
        int best=0,a=-1,b=-1,sign=0;
        uint64_t rows=0;
        for(int j=0;j<32;j++) for(int k=j+1;k<32;k++){
            auto common=active[j]&active[k],different=negative[j]^negative[k];
            for(int s=0;s<2;s++){
                auto mask=common&(s?different:~different);
                int hits=pop(mask);
                if(hits<2) continue;
                int score=hits+pressure*pop(mask&bottleneck);
                if(score>best){
                    best=score; rows=mask; a=j; b=k; sign=s;
                }
            }
        }
        if(!rows) break;
        plan.a[n]=a; plan.b[n]=b;
        plan.minus|=uint32_t(sign)<<n;
        active[a]^=rows; active[b]^=rows;
        while(rows){
            int r=__builtin_ctzll(rows);
            rows&=rows-1;
            terms[r].push_back((32+n)|(((negative[a]>>r)&1)<<7));
            --left[r];
        }
    }
    // Unused entries are x[0] - x[0], including the padding index 63.
    plan.minus|=(~uint32_t(0))<<n;
    stats.adds+=n;
    stats.shared+=n;
    for(int r=0;r<64;r++){
        for(int j=0;j<32;j++) if((active[j]>>r)&1)
            terms[r].push_back(j|(((negative[j]>>r)&1)<<7));
        assert(int(terms[r].size())==left[r]);
        stats.adds+=max(0,left[r]-1);
        stats.terms+=left[r];
        plan.width[r/32]=max<int>(plan.width[r/32],left[r]);
    }
    for(int g=0;g<2;g++){
        stats.width+=plan.width[g];
        for(int s=0;s<plan.width[g];s++) for(int r=g*32;r<(g+1)*32;r++)
            plan.slots.push_back(s<left[r]?terms[r][s]:63);
    }
    stats.bytes+=70+plan.slots.size();
    return plan;
}

static inline __m512i lookup(__m512i q,__m512i table,const uint8_t *p){
    auto code=_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)p));
    auto x=_mm512_permutex2var_epi16(q,code,table);
    return _mm512_mask_sub_epi16(x,_mm512_movepi16_mask(code),_mm512_setzero_si512(),x);
}

static inline void eval60(const Plan &plan,__m512i q,__m512i *out){
    auto a=_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)plan.a)),q);
    auto b=_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)plan.b)),q);
    auto table=_mm512_mask_sub_epi16(_mm512_add_epi16(a,b),plan.minus,a,b);
    auto p=plan.slots.data();
    for(int g=0;g<2;g++){
        auto x=_mm512_setzero_si512(),y=x;
        int n=plan.width[g];
        for(;n>=2;n-=2,p+=64){
            x=_mm512_add_epi16(x,lookup(q,table,p));
            y=_mm512_add_epi16(y,lookup(q,table,p+32));
        }
        if(n){ x=_mm512_add_epi16(x,lookup(q,table,p)); p+=32; }
        out[g]=_mm512_add_epi16(x,y);
    }
}

template<class F> static inline void project(int i,int step,float **y,F eval){
    __m512 sum[4];
    for(int h=0;h<4;h++){
        const auto &v=trace[i].q[step][h];
        auto q=_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)v.qs));
        __m512i z[2];
        eval(h,q,z);
        auto scale=_mm512_set1_ps(_cvtsh_ss(v.d));
        for(int j=0;j<4;j++){
            auto a=j%2?_mm512_extracti64x4_epi64(z[j/2],1):_mm512_castsi512_si256(z[j/2]);
            auto d=_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(a));
            sum[j]=h?_mm512_fmadd_ps(d,scale,sum[j]):_mm512_mul_ps(d,scale);
        }
    }
    for(int j=0;j<4;j++) finish22(y[0]+16*j,sum[j],tiles[i].rows[j].scale);
}

// Relaxation for a paid word A + d*x_z. For d=3,4 search all d-1 donors.
// Ignore conflicts between rewrites (and between donor rows) for an upper bound.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace {
struct Choice { int k, code, charge, next; };
struct Anchor { int count=0; };
constexpr int buckets=1024;
int bucket(int x) {return (uint32_t(x) * 2654435761u) >> 22;}
int bit(unsigned mask) {return __builtin_ctz(mask);}
}

extern "C" int probe(int m,int n,const int8_t* w,const int* refs,const int* cap,
                     const int* room,const int* mask,int64_t* stats) {
    if(m<1||m>40000||n<4||n>24) return -1;
    std::vector<int> codes(m*n);
    std::array<int,8> power{1};
    for(int q=1;q<8;++q) power[q]=power[q-1]*9;
    std::unordered_map<int,std::vector<int>> peers;
    auto free=[&](int r,int j){return (mask[r]>>j)&1;};
    for(int r=0;r<m;++r) {
        if(mask[r]<0 || mask[r]>>n) return -2;
        for(int i=0;i<n;++i) if(free(r,i)) {
            int p=r*n+i;
            peers[std::abs(refs[p])].push_back(r);
            for(int q=0;q<8;++q) codes[p]+=power[q]*w[p*8+q];
        }
    }
    std::array<int,buckets> heads;
    std::vector<Choice> pool;
    struct Donor { int k, t, sign, charge; };
    std::vector<Donor> donors;
    for(int j=0;j<n;++j) {
        // Each (centre, offset, d) has its own one-coordinate residual.
        std::array<std::unordered_map<int,Anchor>,16> anchors;
        for(int r=0;r<m;++r) if(free(r,j)) {
            int b=r*n+j;
            unsigned outer=mask[r] ^ (1u<<j);
            int budget=room[r]+cap[b];
            if(budget<6) continue;
            donors.clear();
            for(unsigned set=outer;set;set&=set-1) {
                int k=bit(set);
                int rk=r*n+k;
                for(int t:peers.at(std::abs(refs[rk]))) {
                    if(t==r||!free(t,j)) continue;
                    int tj=t*n+j;
                    int cost=2*std::max(cap[rk],cap[tj]);
                    int charge=cost-cap[rk];
                    if(charge+5>budget || charge-cap[tj]>room[t]) continue;
                    int s=refs[rk]==refs[t*n+k]?1:-1;
                    donors.push_back({k,tj,s,charge});
                }
            }
            if(donors.size()<2) continue;
            for(int q=0;q<8;++q) {
                int o=w[8*b+q];
                if(!o) continue;
                pool.clear();
                heads.fill(-1);
                for(auto [k,tj,s,cost]:donors) {
                    if(w[8*tj+q]*s!=-o) continue;
                    int v=codes[tj]*s;
                    int& head=heads[bucket(v)];
                    pool.push_back({k,v,cost,head});
                    head=static_cast<int>(pool.size())-1;
                }
                for(int d:{3,4}) {
                    if(int(pool.size())<d-1) continue;
                    int target=codes[b]-o*d*power[q];
                    unsigned hits=0;
                    auto match=[&](int need,unsigned used,int spent) {
                        if(spent+5>budget) return;
                        for(int z=heads[bucket(need)];z>=0;z=pool[z].next) {
                            const auto& a=pool[z];
                            if(a.code!=need || (used&(1u<<a.k))) continue;
                            int rest=budget-spent-a.charge;
                            if(rest<4) continue;
                            unsigned avail=outer & ~used & ~(1u<<a.k) & ~hits;
                            for(;avail;avail&=avail-1) {
                                int i=bit(avail);
                                int h=cap[r*n+i];
                                if(2*std::max(h,4)-h<=rest) hits |= 1u<<i;
                            }
                        }
                    };
                    for(int l=0;l<int(pool.size());++l) {
                        auto a=pool[l];
                        if(d==3) match(target-a.code,1u<<a.k,a.charge);
                        else for(int h=0;h<l;++h) {
                            auto c=pool[h];
                            if(a.k!=c.k) match(target-a.code-c.code,
                                              (1u<<a.k)|(1u<<c.k),a.charge+c.charge);
                        }
                    }
                    for(;hits;hits&=hits-1) {
                        int i=bit(hits);
                        auto& a=anchors[8*(d-3)+q][o*refs[r*n+i]];
                        ++a.count;
                    }
                }
            }
        }
        for(int l=0;l<16;++l) {
            auto out=stats+5*(l/8);
            int gain=0;
            for(auto& entry:anchors[l]) {
                int count=entry.second.count;
                out[0]+=count;
                ++out[1];
                if(count>1) ++out[2];
                gain+=count-1;
            }
            out[3]+=gain;
            out[4]+=std::max(0,gain-2);
        }
    }
    return 0;
}

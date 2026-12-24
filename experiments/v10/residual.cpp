// Fixed anchor A and centre B. Match residuals D=B-V, normalised up to sign.
// All donor and recipient slots added here are private. Only A+D and D may fan out.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>

namespace {
constexpr int N = 195313; // 1 + 2*(1+5+...+5^7)
int sign(int x) { return x < 0 ? -1 : 1; }
struct Term {
    int r,k,t,s,orient,next;
};
struct Option {
    int r,k,t,s,orient,dr,dt;
};
struct State {
    int prev = -1;
    int atom = 0;
    int stamp = -1;
};
struct Solver {
    int m,n;
    const int *code, *ref, *cap;
    std::vector<int> room;
    std::vector<unsigned> free_mask;
    std::vector<int> prev_peer;
    std::vector<State> table;
    std::vector<int> head, index, present, height;
    std::vector<Term> terms;
    std::vector<Option> options;
    std::vector<std::array<int,10>> rows;
    int atoms = 0, timestamp = 0;
    bool free(int r,int j) const {return free_mask[r] & (1u<<j);}
    int c(int r,int j) const {return code[r*n+j];}
    int h(int r,int j) const {return cap[r*n+j];}
    int x(int r,int j) const {return ref[r*n+j];}
    bool valid(const Option& a,int i,int j) const {
        return free(a.r,i) && free(a.r,j) && free(a.r,a.k) &&
               free(a.t,j) && free(a.t,a.k) && room[a.r]>=a.dr && room[a.t]>=a.dt;
    }
    void apply(const Option& a,int i,int j,int d,int atom,int u,int v) {
        free_mask[a.r] ^= (1u<<i)|(1u<<j)|(1u<<a.k);
        free_mask[a.t] ^= (1u<<j)|(1u<<a.k);
        room[a.r]-=a.dr;
        room[a.t]-=a.dt;
        rows.push_back({a.r,i,j,a.k,a.t,a.s,d*a.orient,atom*a.orient,u,v});
    }
    void rollback(size_t start,int before,int dh) {
        while (rows.size()>start) {
            auto [r,i,j,k,t,s,d,a,u,v]=rows.back();
            free_mask[r] |= (1u<<i)|(1u<<j)|(1u<<k);
            free_mask[t] |= (1u<<j)|(1u<<k);
            int ph=2*std::max(h(t,k),h(t,j));
            room[r]+=2*std::max(h(r,i),dh)+ph-h(r,i)-h(r,j)-h(r,k);
            room[t]+=ph-h(t,k)-h(t,j);
            rows.pop_back();
        }
        atoms=before;
    }
    void process(int j,int d) {
        int begin=head[d];
        if (terms[begin].next<0) return;
        int dh=height[d], u=present[d], v=0;
        if (!u) {
            // One paid residual per centre and magnitude. Minimise its depth.
            dh=100;
            for (int l=begin;l>=0;l=terms[l].next) {
                auto [r,k,t,s,o,next]=terms[l];
                int cost=2*std::max(h(r,j),h(t,j));
                if (cost<dh) {
                    dh=cost; u=o*x(r,j); v=-o*s*x(t,j);
                }
            }
        }
        ++timestamp;
        options.clear();
        const int before=atoms;
        size_t start=rows.size();
        for (int l=begin;l>=0;l=terms[l].next) {
            auto [r,k,t,s,o,next]=terms[l];
            if (!free(r,j)||!free(r,k)||!free(t,j)||!free(t,k)) continue;
            int ph=2*std::max(h(t,k),h(t,j));
            int dt=ph-h(t,k)-h(t,j);
            if (room[t]<dt) continue;
            unsigned avail=free_mask[r] & ~((1u<<j)|(1u<<k));
            while (avail) {
                int i=__builtin_ctz(avail);
                avail&=avail-1;
                int dr=ph+2*std::max(h(r,i),dh)-h(r,k)-h(r,j)-h(r,i);
                if (room[r]<dr) continue;
                Option a{r,k,t,s,o,dr,dt};
                int key=o*x(r,i);
                State& hit=table[2*std::abs(key)+(key<0)];
                if (hit.stamp!=timestamp) hit={-1,0,timestamp};
                if (hit.atom) {
                    apply(a,i,j,d,hit.atom,u,v);
                    break;
                }
                if (hit.prev>=0 && valid(options[hit.prev],i,j)) {
                    const Option& b=options[hit.prev];
                    if (b.r==r || b.r==t || b.t==r || b.t==t) continue;
                    hit.atom=++atoms;
                    apply(b,i,j,d,atoms,u,v);
                    apply(a,i,j,d,atoms,u,v);
                    break;
                }
                hit.prev=static_cast<int>(options.size());
                options.push_back(a);
            }
        }
        // Reject break-even groups including the cost of constructing D itself.
        if (rows.size()-start <= static_cast<size_t>(atoms-before+(v!=0)))
            rollback(start,before,dh);
    }
    void run(int max_digit) {
        std::vector<int> last(N,-1);
        prev_peer.assign(m*n,-1);
        for (int i=0;i<n;++i) {
            std::fill(last.begin(),last.end(),-1);
            for (int r=0;r<m;++r) if (free(r,i)) {
                int k=std::abs(c(r,i));
                prev_peer[r*n+i]=last[k];
                last[k]=r;
            }
        }
        std::vector<int> first(m*n,-1);
        for (int r=m-1;r>=0;--r) for(int i=0;i<n;++i) if(free(r,i)) {
            int k=r*n+i;
            if(first[k]<0) first[k]=r;
            int pred=prev_peer[k];
            if(pred>=0) first[pred*n+i]=first[k];
        }
        std::vector<int> digit(N,0);
        for(int d=1;d<N;++d)
            digit[d]=std::max(digit[(d+2)/5],std::abs((d+2)%5-2));
        for(int level=1;level<=max_digit;++level) {
            for(int j=0;j<n;++j) {
                std::fill(present.begin(),present.end(),0);
                for(int r=0;r<m;++r) if(c(r,j) && x(r,j)) {
                    int d=std::abs(c(r,j));
                    present[d]=sign(c(r,j))*x(r,j);
                    height[d]=h(r,j);
                }
                terms.clear(); index.clear();
                for(int r=0;r<m;++r) if(free(r,j)) {
                    unsigned bits=free_mask[r] & ~(1u<<j);
                    while(bits) {
                        int k=__builtin_ctz(bits);
                        bits&=bits-1;
                        for(int t=first[r*n+k];t>=0;t=prev_peer[t*n+k]) {
                            if(t==r||!free(t,j)||!free(t,k)) continue;
                            int s=c(t,k)==c(r,k)?1:-1;
                            int q=c(r,j)-s*c(t,j), d=std::abs(q);
                            if(digit[d]!=level) continue;
                            if(head[d]<0) index.push_back(d);
                            terms.push_back({r,k,t,s,sign(q),head[d]});
                            head[d]=static_cast<int>(terms.size())-1;
                        }
                    }
                }
                for(int d:index) {process(j,d);head[d]=-1;}
            }
        }
    }
};
}

extern "C" int extend(int m,int n,const int* code,const int* ref,const int* cap,
                      const int* room,const int* masks,int limit,int* out,int size) {
    if(m<1||m>40000||n<3||n>24||limit<1||limit>2) return -1;
    Solver a{};
    a.m=m; a.n=n; a.code=code; a.ref=ref; a.cap=cap;
    int top=0;
    for(int k=0;k<m*n;++k) {
        if(code[k]<-97656||code[k]>97656||ref[k]<-1000000||ref[k]>1000000) return -2;
        top=std::max(top,std::abs(ref[k]));
    }
    for(int r=0;r<m;++r) if(masks[r]<0 || (masks[r]>>n)) return -3;
    a.room.assign(room,room+m);
    a.free_mask.assign(masks,masks+m);
    a.head.resize(N,-1); a.present.resize(N); a.height.resize(N);
    a.table.resize(2*top+2);
    a.run(limit);
    if(a.rows.size()>static_cast<size_t>(size)) return -4;
    for(auto& row:a.rows) out=std::copy(row.begin(),row.end(),out);
    return static_cast<int>(a.rows.size());
}

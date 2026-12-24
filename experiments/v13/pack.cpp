// Independence of parity projections certifies a nonzero integer minor.
// The output remains a real basis with signed integer coefficients.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

using Bits = unsigned __int128;

static int first(Bits x) {
    auto lo = static_cast<uint64_t>(x);
    return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll(x >> 64);
}

struct Basis {
    std::array<Bits,128> p{};
    int size = 0;
    int id;
    explicit Basis(int index):id(index){}
    bool append(const Bits* rows, int n) {
        if(size+n>128) return false;
        int pivots[128];
        for(int i=0;i<n;++i) {
            Bits x=rows[i];
            while(x && p[first(x)]) x ^= p[first(x)];
            if(!x) {
                for(int j=0;j<i;++j) p[pivots[j]]=0;
                return false;
            }
            int j=first(x);
            p[j]=x;
            pivots[i]=j;
        }
        size+=n;
        return true;
    }
};

// We conservatively require independent occurrences even for repeated slots.
extern "C" int pack(int m,int width,int count,const int32_t* pairs,
                    const int32_t* sel,int window,int32_t* labels,uint64_t* forms) {
    if(width<1 || width>128 || window<1 || count<0 || m<1) return -1;
    std::vector<Bits> words(count+129);
    for(int j=0;j<128;++j) words[1+j]=Bits(1)<<j;
    for(int i=0;i<count;++i) {
        int64_t a=std::abs(int64_t(pairs[2*i])),b=std::abs(int64_t(pairs[2*i+1]));
        if(a<1 || b<1 || a>=129+i || b>=129+i) return -2;
        words[129+i]=words[a]^words[b];
    }
    for(int i=0;i<129+count;++i) {
        forms[2*i]=uint64_t(words[i]);
        forms[2*i+1]=uint64_t(words[i]>>64);
    }
    std::vector<Basis> active;
    active.reserve(window);
    int total=0;
    for(int r=0;r<m;++r) {
        Bits row[128];
        int n=0;
        for(int j=0;j<width;++j) {
            int64_t id=std::abs(int64_t(sel[r*width+j]));
            if(id>128+count) return -3;
            if(id) row[n++]=words[id];
        }
        if(!n) return -4;
        int choice=-1;
        for(auto& basis:active) {
            if(basis.append(row,n)) {
                choice=basis.id;
                break;
            }
        }
        if(choice<0) {
            if(int(active.size())==window) active.erase(active.begin());
            active.emplace_back(total++);
            if(!active.back().append(row,n)) return -5-r;
            choice=active.back().id;
        }
        labels[r]=choice;
    }
    return total;
}

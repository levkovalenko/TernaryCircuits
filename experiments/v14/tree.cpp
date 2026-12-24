// Greedy basis tree on disjoint coordinate pairs. Every edge costs one add.
// Only a row tied with its current best can improve, and only by one.
#include <bit>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <array>

namespace {
struct State {
    std::vector<int8_t> score;
    uint64_t used = 0;
    int depth = 0;
};
}
extern "C" int grow(int m, int steps, const int8_t* w, int star, int32_t* log) {
    if(m<1 || steps<1 || steps>128) return -1;
    const int words=(m+63)/64;
    std::vector<uint64_t> hit(128*words);
    for(int r=0;r<m;++r) for(int j=0;j<64;++j) {
        int a=w[r*128+2*j], b=w[r*128+2*j+1];
        if(a && b) hit[(2*j+(a!=b))*words+r/64] |= uint64_t(1)<<(r%64);
    }
    std::vector<State> tree(1);
    tree.reserve(steps+1);
    tree[0].score.assign(m,0);
    std::vector<int8_t> best(m,0);
    std::vector<uint64_t> tie(words);
    // Previous scores bound the next marginal of every old edge.
    std::vector<std::array<int,128>> bound(steps+1);
    for(auto& row:bound) row.fill(m);
    for(int step=0;step<steps;++step) {
        int gain=0, parent=-1, action=-1;
        for(int p=0;p<(star ? 1 : step+1);++p) {
            if(*std::max_element(bound[p].begin(),bound[p].end())<=gain) continue;
            std::fill(tie.begin(),tie.end(),0);
            for(int r=0;r<m;++r) if(tree[p].score[r]==best[r])
                tie[r/64] |= uint64_t(1)<<(r%64);
            for(int t=0;t<128;++t) {
                if(bound[p][t]<=gain) continue;
                if((tree[p].used>>(t/2))&1) {bound[p][t]=0;continue;}
                int n=0;
                for(int l=0;l<words;++l) n+=std::popcount(tie[l]&hit[t*words+l]);
                bound[p][t]=n;
                if(n>gain) {gain=n;parent=p;action=t;}
            }
        }
        if(gain<=1) return step;
        int j=action/2, sign=(action&1)?-1:1;
        const auto& src=tree[parent];
        State child{src.score,src.used|(uint64_t(1)<<j),src.depth+1};
        int actual=0;
        for(int r=0;r<m;++r) {
            int a=w[r*128+2*j], b=w[r*128+2*j+1];
            int x=b-sign*a;
            if(src.score[r]==-100 || x>1 || x< -1) child.score[r]=-100;
            else child.score[r]+=(b!=0)-(x!=0);
            if(child.score[r]>best[r]) {
                actual+=child.score[r]-best[r];
                best[r]=child.score[r];
            }
        }
        if(actual!=gain) return -2;
        tree.push_back(std::move(child));
        log[4*step]=parent;log[4*step+1]=action;
        log[4*step+2]=gain;log[4*step+3]=tree.back().depth;
    }
    return steps;
}

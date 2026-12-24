#include <algorithm>
#include <cstdint>

// 13 target directions. A mask records which can be reached in 1, <=2,
// or <=3 terms. Loss is the total frequency of targets missed at a threshold.
namespace {
constexpr int all=(1<<13)-1;
struct Search {
    const int32_t *options,*weight,*cost;
    int32_t *answer;
    int count,limit,lower,best;
    int chosen[5]{};
    bool visit(int depth,int start,int one,int two,int three) {
        if(three==all) {
            int value=cost[one]+weight[all^one]+weight[all^two];
            if(value<best) {
                best=value;
                std::copy_n(chosen,depth,answer);
                std::fill(answer+depth,answer+limit,-1);
                if(best==lower) return true;
            }
        }
        if(depth>=limit || depth>=5) return false;
        for(int i=start;i<count;++i) {
            auto opt=options+3*i;
            int a=one|opt[0], b=two|opt[1], c=three|opt[2];
            if(a==one && b==two && c==three) continue;
            if(depth+1==limit && c!=all) continue;
            chosen[depth]=i;
            if(visit(depth+1,i+1,a,b,c)) return true;
        }
        return false;
    }
};
}

extern "C" int solve(int count,const int32_t* options,const int32_t* weight,
                     const int32_t* cost,int limit,int lower,int32_t* answer) {
    if(limit<1 || limit>5 || count<1) return -1;
    Search s{options,weight,cost,answer,count,limit,lower,INT32_MAX};
    s.visit(0,0,0,0,0);
    return s.best;
}

// One sparse factor. A target drops its centre B and changes 2 or 3 slots
// by signed differences summing to B. New nodes replace pairs in donor rows.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {
int sg(int x){return x<0?-1:1;}
struct Link {int ref,delta,donor,next;};
struct Move {int slot,ref,delta,donor,price,next;};
struct Duo {int i,j,delta,next;};
struct Layer {
    int m,n,width,old,limit,arity;
    int *sel,*pairs,*stat;
    const int *seg,*code,*cap;
    std::vector<int> head,room;
    std::vector<Link> links;
    std::vector<Move> moves;
    int added=0;
    std::vector<Duo> duos{};
    std::array<int,4096> index2{};
    std::array<int,4096> stamp{};
    int clock=0;
    void link(int key,int ref,int delta,int donor){
        links.push_back({ref,delta,donor,head[key]});
        head[key]=int(links.size())-1;
    }
    void index(int j){
        head.assign(old,-1);
        links.clear();
        // Existing binary sums are available to all consumers for free.
        for(int id=129;id<old;++id){
            if(seg[id]>=0) continue;
            const int* p=pairs+2*(id-129);
            for(int t=0;t<2;++t){
                int y=p[t], x=p[1-t];
                if(seg[std::abs(y)]==j)
                    link(std::abs(x),sg(x)*id,sg(x)*sg(y)*code[std::abs(y)],-1);
            }
        }
        // One fresh sum can be paid for by a shorter donor reduction.
        for(int d=0;d<m;++d){
            int y=sel[d*n+j];
            if(!y||std::abs(y)>=old||seg[std::abs(y)]!=j) continue;
            for(int k=0;k<n;++k){
                int a=d*n+k,x=sel[a];
                if(!x||std::abs(x)>=old||k==j||seg[std::abs(x)]==j) continue;
                if(std::abs(cap[std::abs(x)]-cap[std::abs(y)])>room[d]) continue;
                link(std::abs(x),sg(x),sg(x)*sg(y)*code[std::abs(y)],a);
            }
        }
    }
    void collect(int r,int j,int slot,int anchor,int shift,int available){
        int cost=cap[std::abs(sel[slot])];
        if(shift && cap[std::abs(anchor)]-cost<=available)
            moves.push_back({slot,anchor,-shift,-1,cap[std::abs(anchor)]-cost,-1});
        for(int l=head[std::abs(anchor)];l>=0;l=links[l].next){
            auto [ref,delta,a,next]=links[l];
            int price;
            if(a>=0){
                int d=a/n, x=std::abs(sel[a]), y=std::abs(sel[d*n+j]);
                if(d==r||x!=std::abs(anchor)||!y||y>=old||seg[y]!=j) continue;
                if(std::abs(cap[x]-cap[y])>room[d]) continue;
                price=2*std::max(cap[x],cap[y])-cost;
            }else price=cap[std::abs(ref)]-cost;
            int diff=sg(anchor)*delta-shift;
            if(diff && price<=available)
                moves.push_back({slot,sg(anchor)*ref,diff,a,price,-1});
        }
    }
    static bool distinct(const Move& a,const Move& b,int n){
        return a.slot!=b.slot && (a.donor<0||b.donor<0||a.donor/n!=b.donor/n);
    }
    int search(int goal,int budget,std::array<int,4>& pick) {
        // Unsigned multiplication hashes only the bucket. Always compare exact deltas.
        int tab[1024];
        std::fill(tab,tab+1024,-1);
        auto bucket=[](int v){return (uint32_t(v)*2654435761u)>>22;};
        int count=int(moves.size());
        for(int i=0;i<count;++i){
            auto& a=moves[i];
            int need=goal-a.delta;
            for(int p=tab[bucket(need)];p>=0;p=moves[p].next){
                auto& b=moves[p];
                if(b.delta==need && a.price+b.price<=budget && distinct(a,b,n)){
                    pick={i,p,0}; return 2;
                }
            }
            auto h=bucket(a.delta);
            a.next=tab[h];tab[h]=i;
        }
        if(arity<3) return 0;
        for(int i=0;i<count;++i){
            auto& a=moves[i];
            for(int t=i+1;t<count;++t){
                auto& b=moves[t];
                if(a.slot==b.slot) continue;
                int need=goal-a.delta-b.delta;
                for(int p=tab[bucket(need)];p>t;p=moves[p].next){
                    auto& c=moves[p];
                    if(c.delta==need && a.price+b.price+c.price<=budget &&
                       distinct(a,b,n)&&distinct(a,c,n)&&distinct(b,c,n)){
                        pick={i,t,p};return 3;
                    }
                }
            }
        }
        if(arity<4 || count<4) return 0;
        // Split a quartet after the second index. The table contains only
        // earlier pairs, so every ordered combination is tested at most once.
        duos.clear();
        ++clock;
        auto bucket2=[](int v){return (uint32_t(v)*2654435761u)>>20;};
        for(int t=2;t+1<count;++t){
            int j=t-1;
            for(int i=0;i<j;++i){
                auto& a=moves[i];
                auto& b=moves[j];
                if(!distinct(a,b,n)) continue;
                int diff=a.delta+b.delta;
                auto h=bucket2(diff);
                int last=stamp[h]==clock?index2[h]:-1;
                stamp[h]=clock;index2[h]=int(duos.size());
                duos.push_back({i,j,diff,last});
            }
            auto& c=moves[t];
            for(int k=t+1;k<count;++k){
                auto& d=moves[k];
                if(c.slot==d.slot) continue;
                int need=goal-c.delta-d.delta;
                auto h=bucket2(need);
                if(stamp[h]!=clock) continue;
                for(int l=index2[h];l>=0;l=duos[l].next){
                    auto [u,v,delta,next]=duos[l];
                    if(delta!=need) continue;
                    auto& a=moves[u];
                    auto& b=moves[v];
                    if(a.price+b.price+c.price+d.price<=budget &&
                       distinct(a,c,n)&&distinct(a,d,n)&&distinct(b,c,n)&&
                       distinct(b,d,n)&&distinct(c,d,n)){
                        pick={u,v,t,k};return 4;
                    }
                }
            }
        }
        return 0;
    }
    void process(int r,int j){
        int pos=r*n+j,y=sel[pos],id=std::abs(y);
        if(!y||id>=old||seg[id]!=j) return;
        int budget=room[r]+cap[id];
        moves.clear();
        // Negative price is possible for a change that drops a previous child.
        // The extra allowance only broadens search. Each full rewrite is checked.
        int allowance=budget+2*limit;
        for(int k=0;k<n;++k){
            int a=r*n+k,x=sel[a],u=std::abs(x);
            if(!x||u>=old||k==j||seg[u]==j) continue;
            collect(r,j,a,x,0,allowance);
            if(seg[u]<0){
                const int* p=pairs+2*(u-129);
                for(int t=0;t<2;++t){
                    int z=p[t];
                    if(seg[std::abs(z)]==j)
                        collect(r,j,a,sg(x)*p[1-t],sg(x)*sg(z)*code[std::abs(z)],allowance);
                }
            }
        }
        std::array<int,4> pick{};
        int take=search(sg(y)*code[id],budget,pick);
        if(!take) return;
        ++stat[take==4?3:take-2];
        sel[pos]=0;
        room[r]=budget;
        for(int h=0;h<take;++h){
            auto a=moves[pick[h]];
            int value=a.ref;
            if(a.donor>=0){
                int d=a.donor/n;
                int left=sel[a.donor], right=sel[d*n+j];
                room[d]-=std::abs(cap[std::abs(left)]-cap[std::abs(right)]);
                int new_id=old+added++;
                pairs[2*(new_id-129)]=left;
                pairs[2*(new_id-129)+1]=right;
                sel[a.donor]=new_id;
                sel[d*n+j]=0;
                value=a.ref*new_id;
            }else ++stat[2];
            room[r]-=a.price;
            sel[a.slot]=value;
        }
    }
    int run(){
        room.assign(m,limit);
        for(int t=0;t<m*n;++t) room[t/n]-=cap[std::abs(sel[t])];
        for(int j=0;j<width;++j){
            index(j);
            for(int r=0;r<m;++r) process(r,j);
        }
        return *std::min_element(room.begin(),room.end())<0?-1:added;
    }
};
}
extern "C" int extend_factor(int m,int n,int width,int old,int limit,int arity,
                            int* sel,int* pairs,int* stat,const int* seg,const int* code,const int* cap){
    if(m<1||m>40000||width>n||n>32||width<1||old<129||arity<2||arity>4) return -2;
    Layer layer{m,n,width,old,limit,arity,sel,pairs,stat,seg,code,cap,{},{},{},{}};
    return layer.run();
}

// Simultaneously mark the live cone of 64 independent slices. No sharing
// between different inputs. Compare the same set of real output requests.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <sstream>
using namespace std;
struct Net {
    vector<array<int,3>> children;
    vector<array<int,4>> outputs;
    vector<uint64_t> live;
    vector<int> roots;
    explicit Net(string path) {
        ifstream f(path);
        int n,k;
        f>>n>>k;
        assert(f && n>0 && k==3281);
        children.resize(n+9);
        outputs.resize(k);
        live.resize(n+9);
        vector<bool> seen(n+9);
        auto edge=[&](int limit){
            int x;
            f>>x;
            if(x<0) x=~x;
            assert(f && x>=0 && x<limit);
            return x;
        };
        for(int i=9;i<n+9;i++) {
            string op;
            f>>op;
            for(int &x:children[i]) x=edge(i);
        }
        for(auto &row:outputs) for(int &x:row) {
            x=edge(n+9);
            if(x>=9 && !seen[x]) {roots.push_back(x);seen[x]=true;}
        }
        assert(roots.size()==6639);
    }
    pair<int,int> count(const uint64_t *mask) {
        fill(live.begin(),live.end(),0);
        for(int t=0;t<3281;t++) for(int u:outputs[t]) live[u]|=mask[t];
        int bound=0,cost=0;
        for(int u:roots) bound+=__builtin_popcountll(live[u]);
        for(int i=int(live.size())-1;i>=9;i--) {
            auto m=live[i];
            cost+=__builtin_popcountll(m);
            for(int x:children[i]) live[x]|=m;
        }
        return {bound,cost};
    }
};
int main(){
    vector<Net> nets;
    for(int n=28;n<=31;n++) nets.emplace_back("../v"+to_string(n)+"/cache/net");
    ifstream f("../v28/cache/sets",ios::binary),census("../v28/out/census.csv");
    string line;
    getline(census,line);
    cout<<"name,slices,output_bound,bdd,aig,xag,lut3\n";
    int total=0;
    while(getline(census,line)){
        stringstream in(line);
        string name,rows,ng;
        getline(in,name,',');getline(in,rows,',');getline(in,ng,',');
        int slices=stoi(ng)*16;
        assert(slices%64==0);
        long long cost[4]={},lb=0;
        for(int g=0;g<slices;g+=64){
            uint64_t seen[64][52],mask[3281]={};
            f.read((char *)seen,sizeof(seen));
            assert(f);
            for(int r=0;r<64;r++) for(int j=0;j<52;j++)
                for(uint64_t a=seen[r][j];a;a&=a-1) {
                    int t=64*j+__builtin_ctzll(a);
                    assert(t<3281);
                    mask[t]|=1ull<<r;
                }
            int expected=-1;
            for(int j=0;j<4;j++) {
                auto [b,n]=nets[j].count(mask);
                if(!j) {expected=b;lb+=b;}
                assert(b==expected && n>=b);
                cost[j]+=n;
            }
        }
        cout<<name<<','<<slices<<','<<lb;
        for(auto n:cost) cout<<','<<n;
        cout<<'\n';
        total+=slices;
    }
    assert(total==363136 && f.peek()==EOF);
}

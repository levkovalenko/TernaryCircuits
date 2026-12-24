#include "../v46/common.hpp"
#include <map>
struct Matrix { int rows,ng; long long offset,nnz; };
struct Cost {
    long long direct=0,shared=0,both=0,terms=0;
};
int main(int argc,char **argv){
    assert(argc==2);
    std::ifstream file(argv[1],std::ios::binary);
    std::map<std::string,Matrix> db;
    Matrix m;
    std::string name;
    while(std::cin>>name>>m.rows>>m.ng>>m.offset>>m.nnz) db[name]=m;
    assert(db.size()==401);
    auto load=[&](Matrix a){
        std::vector<uint8_t> v(size_t(a.rows)*a.ng*28);
        file.seekg(a.offset);
        file.read((char*)v.data(),v.size());
        assert(file);
        return v;
    };
    puts("layer,pair,group,direct,shared,both,terms");
    for(int layer=0;layer<64;layer++) for(int kv=0;kv<=1;kv++){
        std::string prefix="blk."+std::to_string(layer)+".";
        if(kv&&!db.count(prefix+"attn_k.weight")) continue;
        auto a=db.at(prefix+(kv?"attn_k.weight":"ffn_gate.weight"));
        auto b=db.at(prefix+(kv?"attn_v.weight":"ffn_up.weight"));
        assert(a.rows==b.rows && a.ng==b.ng && a.ng==40);
        auto x=load(a),y=load(b);
        std::vector<Cost> cost(a.ng*4);
        for(int r=0;r<a.rows;r++) for(int g=0;g<a.ng;g++){
            uint8_t u[128],v[128];
            auto off=(size_t(r)*a.ng+g)*28;
            unpack(x.data()+off,u); unpack(y.data()+off,v);
            for(int h=0;h<4;h++){
                auto &c=cost[4*g+h];
                int na=0,nb=0,same=0,opposite=0;
                for(int l=32*h;l<32*h+32;l++){
                    int i=int(u[l])-1,j=int(v[l])-1;
                    na+=i!=0; nb+=j!=0;
                    same+=i*j==1; opposite+=i*j==-1;
                }
                // Independent signs are free. Shared sums and differences
                // each save one addition per non-first term.
                int direct=na-(na>0)+nb-(nb>0);
                c.direct+=direct;
                c.shared+=direct-(same-(same>0))-(opposite-(opposite>0));
                c.both+=same+opposite;
                c.terms+=na+nb;
            }
        }
        long long terms=0;
        for(int i=0;i<4*a.ng;i++){
            auto c=cost[i];
            terms+=c.terms;
            printf("%d,%s,%d,%lld,%lld,%lld,%lld\n",layer,kv?"kv":"ffn",i,c.direct,c.shared,c.both,c.terms);
        }
        assert(terms==a.nnz+b.nnz);
        fflush(stdout);
    }
}

#include "../v46/common.hpp"
#include <map>
namespace tc17 {
#include "joint.hpp"
}
struct Matrix { int rows,ng; long long offset,nnz; };
int main(int argc,char **argv){
    assert(argc==2);
    std::ifstream file(argv[1],std::ios::binary),inputs("cache/shared.bin",std::ios::binary);
    std::map<std::string,Matrix> db;
    Matrix m;
    std::string name;
    while(std::cin>>name>>m.rows>>m.ng>>m.offset>>m.nnz) db[name]=m;
    auto load=[&](Matrix a){
        std::vector<uint8_t> v(size_t(a.rows)*a.ng*28);
        file.seekg(a.offset);
        file.read((char*)v.data(),v.size());
        assert(file);
        return v;
    };
    puts("layer,pair,mode,round,position,repeats,busy_s,wall_s,majflt");
    for(int layer=0;layer<64;layer++) for(int kv=0;kv<=1;kv++){
        std::string prefix="blk."+std::to_string(layer)+".";
        if(kv&&!db.count(prefix+"attn_k.weight")) continue;
        auto a=db.at(prefix+(kv?"attn_k.weight":"ffn_gate.weight"));
        auto b=db.at(prefix+(kv?"attn_v.weight":"ffn_up.weight"));
        assert(a.rows==b.rows && a.ng==b.ng && a.ng==40);
        static_assert(sizeof(block_q8_0)==34);
        std::vector<block_q8_0> q(16*160);
        inputs.read((char*)q.data(),q.size()*sizeof(block_q8_0));
        assert(inputs);
        int nt=a.rows/16;
        auto x=load(a),y=load(b);
        std::vector<Seven42> left(nt*40),right(nt*40);
        std::vector<Pair50> joint(nt*40);
        for(int r=0;r<a.rows;r++) for(int g=0;g<40;g++){
            uint8_t u[128],v[128];
            auto off=(size_t(r)*40+g)*28;
            unpack(x.data()+off,u); unpack(y.data()+off,v);
            int i=g*nt+r/16,j=r%16;
            encode42(left[i],j,u); encode42(right[i],j,v);
            encode50(joint[i],j,u,v);
            left[i].scale[j]=joint[i].part[0].scale[j]=get(x.data()+off+26);
            right[i].scale[j]=joint[i].part[1].scale[j]=get(y.data()+off+26);
        }
        std::vector<float> out(2*a.rows),ref;
        float *ya=out.data(),*yb=ya+a.rows;
        auto run=[&](int kind,int step){
            const auto *vec=q.data()+160*step;
            std::fill(out.begin(),out.end(),0.f);
            if(kind==0){
                for(int g=0;g<40;g++) seven42<1>(left.data()+nt*g,nt,vec+g*4,160,&ya);
                for(int g=0;g<40;g++) seven42<1>(right.data()+nt*g,nt,vec+g*4,160,&yb);
            }else if(kind==1){
                for(int g=0;g<40;g++){
                    seven42<1>(left.data()+nt*g,nt,vec+g*4,160,&ya);
                    seven42<1>(right.data()+nt*g,nt,vec+g*4,160,&yb);
                }
            }else{
                for(int g=0;g<40;g++) common50(joint.data()+nt*g,nt,vec+g*4,ya,yb);
            }
            asm volatile("" ::: "memory");
        };
        bool timed=(!kv && (layer==0||layer==31||layer==63)) || (kv && layer==31);
        for(int i=0;i<16;i++){
            run(0,i); ref=out;
            for(int k=1;k<=2;k++){
                run(k,i);
                assert(!memcmp(ref.data(),out.data(),out.size()*sizeof(float)));
            }
        }
        if(!timed) continue;
        int repeats=kv?16:1;
        for(int r=0;r<6;r++) for(int j=0;j<3;j++){
            int k=(r+j)%3;
            auto major=faults();
            double cpu=busy(),t=wall();
            for(int rep=0;rep<repeats;rep++) for(int i=0;i<16;i++) run(k,i);
            t=wall()-t;
            cpu=busy()-cpu;
            printf("%d,%s,%d,%d,%d,%d,%.4f,%.9f,%ld\n",layer,kv?"kv":"ffn",k,r,j,repeats,cpu,t,faults()-major);
            fflush(stdout);
        }
    }
    assert(inputs.peek()==EOF);
    fprintf(stderr,"80 pairs x 16 real activations verified\n");
}

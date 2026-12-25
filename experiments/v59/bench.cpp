#include "harness.hpp"

struct Program {
    vector<uint16_t> bytes;
    void read(const string &name){
        ifstream f(name,ios::ate|ios::binary);
        assert(f && f.tellg()>0 && f.tellg()%2==0);
        bytes.resize(f.tellg()/2);
        load(name,bytes.data(),bytes.size()*2);
    }
    const uint16_t *pc[panels][4];
    void link(){
        auto p=bytes.data();
        for(auto &panel:pc) for(auto &group:panel){
            group=p;
            assert(p+33<=bytes.data()+bytes.size() && *p<480);
            auto count=(const uint8_t*)(p+1);
            p+=33+2*(*p)+accumulate(count,count+64,0);
        }
        assert(p==bytes.data()+bytes.size());
    }
};
using Batch=short __attribute__((vector_size(64)));
template<int B> static void graph(const Program &prog,int i,int step,float **y){
    using V=conditional_t<B==1,short,Batch>;
    alignas(64) V slots[1024];
    __m512 sum[B][4];
    for(int h=0;h<4;h++){
        const uint16_t *p=prog.pc[i][h];
        int n=*p++;
        auto count=(const uint8_t*)p;
        p+=32;
        for(int j=0;j<32;j++){
            V x;
            if constexpr(B==1) x=trace[i].q[step][h].qs[j];
            else for(int b=0;b<B;b++) x[b]=trace[i].q[step+b][h].qs[j];
            slots[2*j]=x;
            slots[2*j+1]=-x;
        }
        for(int j=0;j<n;j++,p+=2){
            V t=slots[p[0]]+slots[p[1]];
            slots[64+2*j]=t;
            slots[65+2*j]=-t;
        }
        alignas(64) short tmp[B][64];
        for(int row=0;row<64;row++){
            V x{};
            auto end=p+count[row];
            if(p!=end) x=slots[*p++];
            while(p!=end) x+=slots[*p++];
            if constexpr(B==1) tmp[0][row]=x;
            else for(int b=0;b<B;b++) tmp[b][row]=x[b];
        }
        for(int b=0;b<B;b++){
            auto scale=_mm512_set1_ps(_cvtsh_ss(trace[i].q[step+b][h].d));
            for(int j=0;j<4;j++){
                auto q=_mm256_load_si256((const __m256i*)(tmp[b]+16*j));
                auto z=_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(q));
                sum[b][j]=h?_mm512_fmadd_ps(z,scale,sum[b][j]):_mm512_mul_ps(z,scale);
            }
        }
    }
    for(int b=0;b<B;b++) for(int j=0;j<4;j++)
        finish22(y[b]+16*j,sum[b][j],tiles[i].rows[j].scale);
}
template<int B> static void experiment(const Program *programs){
    measure<B>({B==1?"v42":"v46","k2","k4","k8","direct"},[&](int k){
        if(!k) sweep<B>(baseline<B>);
        else sweep<B>([&](int i,int step,float **y){graph<B>(programs[k-1],i,step,y);});
    });
}
int main(){
    init("cache");
    sweep<1>(baseline<1>);
    validate();
    Program programs[4];
    int i=0;
    for(int k:{2,4,8,65}){
        programs[i].read("cache/k"+to_string(k));
        programs[i++].link();
    }
    puts("batch,mode,round,position,repeats,busy_s,wall_s,majflt");
    experiment<1>(programs);
    experiment<32>(programs);
}

#include "dictionary.hpp"

int main(){
    init("../v59/cache");
    sweep<1>(baseline<1>);
    validate();
    ofstream stats("out/costs.csv");
    stats<<"pressure,direct,shared,adds,terms,width,bytes\n";
    vector<array<Plan,4>> plans[3];
    for(int k=0;k<3;k++){
        int pressure=array<int,3>{0,4,32}[k];
        plans[k].resize(panels);
        Stats s;
        for(int i=0;i<panels;i++) for(int h=0;h<4;h++){
            auto &p=plans[k][i][h];
            p=synth(weights[i],h,pressure,s);
            // Basis vectors plus adversarial int8 limits.
            for(int t=0;t<35;t++){
                alignas(64) int16_t q[32],out[64];
                for(int j=0;j<32;j++)
                    q[j]=t<32?(t==j):t==32?-128:t==33?127:(j%2?127:-128);
                __m512i z[2];
                eval60(p,_mm512_load_si512(q),z);
                memcpy(out,z,sizeof(out));
                for(int r=0;r<64;r++){
                    uint8_t u[128];
                    unpack(weights[i].bytes[r],u);
                    int v=0;
                    for(int j=0;j<32;j++) v+=q[j]*(int(u[32*h+j])-1);
                    assert(v==out[r]);
                }
            }
        }
        stats<<pressure<<","<<s.direct<<","<<s.shared<<","<<s.adds<<","<<s.terms<<","<<s.width<<","<<s.bytes<<"\n";
    }
    stats.close();
    puts("batch,mode,round,position,repeats,busy_s,wall_s,majflt");
    measure<1>({"v42","freq","tail4","tail32"},[&](int k){
        if(!k) sweep<1>(baseline<1>);
        else sweep<1>([&](int i,int step,float **y){
            project(i,step,y,[&](int h,__m512i q,__m512i *out){
                eval60(plans[k-1][i][h],q,out);
            });
        });
    });
}

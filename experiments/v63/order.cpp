#ifndef MAX_STEPS
#define MAX_STEPS 8
#endif
#include "../v46/common.hpp"
using namespace std;
constexpr int count_m=32,steps=MAX_STEPS,rows=17408,ng=40,n=rows/64;
struct Matrix {
    vector<Seven42> base;
    vector<Block61<true>> dense;
    vector<Block61<false>> full;
    block_q8_0 inputs[steps][ng*4];
    void init(ifstream &model,ifstream &file,int i){
        string name;
        int m,g;
        long long offset,nnz;
        cin>>name>>m>>g>>offset>>nnz;
        assert(cin && name=="blk."+to_string(i)+".ffn_gate.weight" && m==rows && g==ng);
        vector<uint8_t> data(28LL*ng*rows);
        model.seekg(offset); model.read((char*)data.data(),data.size());
        file.read((char*)inputs,sizeof(inputs));
        file.seekg((64-steps)*ng*4*sizeof(block_q8_0),ios::cur);
        assert(file && model);
        base.resize(n*ng*4); dense.resize(n*ng); full.resize(n*ng);
        for(int r=0;r<rows;r++) for(int j=0;j<ng;j++){
            uint8_t u[128];
            auto p=&data[28LL*(r*ng+j)];
            unpack(p,u);
            auto d=get(p+26);
            auto &t=base[j*n*4+r/16];
            t.scale[r%16]=d;
            encode42(t,r%16,u);
            encode61(dense[j*n+r/64],r%64,u,d);
            encode61(full[j*n+r/64],r%64,u,d);
        }
    }
    __attribute__((noinline)) void apply(int k,int step,float *y) const {
        auto a=inputs[step];
        fill_n(y,rows,0.f);
        for(int g=0;g<ng;g++){
            if(!k) seven42<1>(base.data()+g*n*4,4*n,a+4*g,4*ng,&y);
            else if(k==1) group61(dense.data()+g*n,n,a+4*g,y);
            else group61(full.data()+g*n,n,a+4*g,y);
        }
        asm volatile("" ::: "memory");
    }
};
static Matrix mat[count_m];
static float output63[count_m][steps][rows],reference63[count_m][steps][rows];
int main(int argc,char **argv){
    assert(argc==2);
    ifstream model(argv[1],ios::binary),inputs("cache/inputs",ios::binary);
    for(int i=0;i<count_m;i++) mat[i].init(model,inputs,i);
    assert(inputs.peek()==EOF);
    auto run=[](int mode){
        int k=mode/2;
        for(int i=0;i<count_m*steps;i++){
            int m=(mode&1)?i%count_m:i/steps;
            int b=(mode&1)?i/count_m:i%steps;
            mat[m].apply(k,b,output63[m][b]);
        }
    };
    run(0); memcpy(reference63,output63,sizeof(output63));
    puts("round,position,mode,order,busy_s,wall_s,majflt");
    for(int r=0;r<6;r++) for(int p=0;p<6;p++){
        // Balanced Latin square: every position and every ordered adjacency once.
        int k=(r+array<int,6>{0,1,5,2,4,3}[p])%6;
        auto before=faults();
        double cpu=busy(),t=wall();
        run(k);
        t=wall()-t; cpu=busy()-cpu;
        long misses=faults()-before;
        assert(!memcmp(reference63,output63,sizeof(output63)));
        printf("%d,%d,%s,%s,%.4f,%.9f,%ld\n",r,p,k<2?"v42":k<4?"lut7":"lut8",
                k%2?"stream":"repeat",cpu,t,misses);
        fflush(stdout);
    }
}

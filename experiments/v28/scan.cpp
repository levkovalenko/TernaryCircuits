#include <array>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>
#include <cassert>
#include <algorithm>
using namespace std;
using Bits=array<uint64_t,52>;
int main(int argc,char **argv){
    assert(argc==3);
    FILE *f=fopen(argv[1],"rb"),*sets=fopen(argv[2],"wb");
    assert(f && sets);
    string name;
    int rows,ng;
    int64_t offset,expected;
    int tag[6561],nz[6561];
    for(int t=0;t<6561;++t){
        tag[t]=abs(t-3280);
        nz[t]=0;
        for(int i=0,v=t;i<8;i++,v/=3) nz[t]+=v%3!=1;
    }
    cout<<"name,rows,groups,nnz,octets,unique,constant,full_slices,min_unique,max_unique\n";
    while(cin>>name>>rows>>ng>>offset>>expected){
        vector<Bits> seen(ng*16);
        vector<uint8_t> data(ng*28*16);
        int64_t check=0,zeros=0,n=0;
        assert(!fseek(f,offset,SEEK_SET));
        for(int b=0;b<rows;b+=16){
            assert(fread(data.data(),1,data.size(),f)==data.size());
            for(int j=0;j<ng*16;j++){
                auto src=data.data()+28*j;
                uint8_t u[128];
                for(int h=0,p=1;h<5;h++,p*=3){
                    for(int i=0;i<16;i++) u[h*16+i]=(uint8_t(src[i]*p)*3)>>8;
                    for(int i=0;i<8;i++) u[80+h*8+i]=(uint8_t(src[i+16]*p)*3)>>8;
                    if(h<4) for(int i=0;i<2;i++) u[120+h*2+i]=(uint8_t(src[i+24]*p)*3)>>8;
                }
                for(int q=0;q<16;q++){
                    int t=0;
                    for(int i=7;i>=0;i--) t=3*t+u[q*8+i];
                    check+=nz[t];
                    int id=tag[t];
                    zeros+=id==0;
                    seen[16*(j%ng)+q][id/64]|=1ull<<(id%64);
                }
            }
        }
        assert(check==expected);
        int full=0,lo=3281,hi=0;
        for(auto &s:seen){
            int a=0;
            for(auto x:s) a+=__builtin_popcountll(x);
            n+=a; full+=a==3281; lo=min(lo,a); hi=max(hi,a);
        }
        assert(fwrite(seen.data(),sizeof(Bits),seen.size(),sets)==seen.size());
        cout<<name<<','<<rows<<','<<ng<<','<<check<<','<<int64_t(rows)*ng*16<<','<<n
            <<','<<zeros<<','<<full<<','<<lo<<','<<hi<<endl;
    }
    assert(!fclose(f) && !fclose(sets));
}

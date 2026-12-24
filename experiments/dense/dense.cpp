#include "kernels.hpp"
#include <memory>
static unique_ptr<Data> data_;
static vector<float> fp;
static vector<uint16_t> halfs,bfs;
static vector<uint8_t> bytes;
constexpr int D=G*K;
extern "C" float *initialize(){
 data_=make_unique<Data>();
 fp.resize(N*D);
 halfs.resize(N*D);
 bfs.resize(N*D);
 bytes.resize(N*D);
 auto& d=*data_;
 for(int g=0;g<G;g++)for(int r=0;r<N;r++){
  const float s=_cvtsh_ss(d.scales[g*N+r]);
  for(int i=0;i<K;i++){
    int j=g*K+i,t=(r/16)*16*D;
    int a=d.ref[(g*N+r)*K+i];
    float val=s*a;
    fp[r*D+j]=val;
    halfs[t+j*16+r%16]=_cvtss_sh(val,0);
    uint32_t v; memcpy(&v,&val,4);
    bfs[t+(j/2)*32+(r%16)*2+j%2]=(v+32767+((v>>16)&1))>>16;
    bytes[((g*N+r/16*16)*K)+(i/4)*64+(r%16)*4+(i%4)]=a+1;
  }
 }
 return fp.data();
}
template<int Batch,bool BF> void dense(const float* x,float* y){
 constexpr int S=BF?2:1, P=Batch==1?1:8;
 alignas(64) uint32_t packed[D/S][Batch];
 for(int j=0;j<D/S;j++)for(int b=0;b<Batch;b++){
   uint32_t a;memcpy(&a,x+b*D+j*S,4);
   if constexpr(BF){uint32_t h;memcpy(&h,x+b*D+j*S+1,4);a=(a>>16)|(h&0xffff0000u);}
   packed[j][b]=a;
 }
 for(int r=0;r<N;r+=16){
    for(int b=0;b<Batch;b+=P){
      __m512 acc[P==1?4:P]={};
      for(int k=0;k<D/S;k+=4){
        #pragma GCC unroll 4
        for(int h=0;h<4;h++){
          int j=k+h;
          if constexpr(BF){
            auto w=(__m512bh)_mm512_loadu_si512(bfs.data()+r*D+j*32);
            #pragma GCC unroll 8
            for(int i=0;i<P;i++){
              auto a=(__m512bh)_mm512_set1_epi32(packed[j][b+i]);
              auto &z=acc[P==1?h:i];
              z=_mm512_dpbf16_ps(z,w,a);
            }
          }else{
            auto w=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(halfs.data()+r*D+j*16)));
            #pragma GCC unroll 8
            for(int i=0;i<P;i++){
              auto a=_mm512_castsi512_ps(_mm512_set1_epi32(packed[j][b+i]));
              auto &z=acc[P==1?h:i];
              z=_mm512_fmadd_ps(w,a,z);
            }
          }
        }
      }
      if constexpr(P==1)acc[0]=(acc[0]+acc[1])+(acc[2]+acc[3]);
      for(int i=0;i<P;i++)_mm512_storeu_ps(y+(b+i)*N+r,acc[i]);
    }
 }
}
template<int Batch> void i8(const int8_t*x,float*y){
 constexpr int T=Batch==1?1:8;
 fill_n(y,N*Batch,0.f);
 for(int g=0;g<G;g++){
  int sums[Batch]; for(int b=0;b<Batch;b++){auto a=x+b*D+g*K;sums[b]=accumulate(a,a+K,0);}
  for(int r=0;r<N;r+=16){
    auto scale=scales16(data_->scales.data()+g*N+r);
    for(int t=0;t<Batch;t+=T){
      __m512i acc[T==1?4:T]={};
      for(int k=0;k<32;k+=4){
        #pragma GCC unroll 4
        for(int h=0;h<4;h++){
          auto w=_mm512_loadu_si512(bytes.data()+(g*N+r)*K+(k+h)*64);
          #pragma GCC unroll 8
          for(int b=0;b<T;b++){
            auto a=_mm512_broadcastd_epi32(_mm_loadu_si32(x+(t+b)*D+g*K+(k+h)*4));
            auto& z=acc[T==1?h:b];
            z=_mm512_dpbusd_epi32(z,w,a);
          }
        }
      }
      if constexpr(T==1)acc[0]=_mm512_add_epi32(_mm512_add_epi32(acc[0],acc[1]),_mm512_add_epi32(acc[2],acc[3]));
      for(int b=0;b<T;b++){
          auto a=x+(t+b)*D+g*K;
          add16(y+(t+b)*N+r,scale,_mm512_sub_epi32(acc[b],_mm512_set1_epi32(sums[t+b])));
      }
    }
  }
 }
}
extern "C" void project(int kind,int batch,const float*x,const int8_t* xi,float*y){
 if(batch==1){
   if(kind==0)dense<1,false>(x,y);
   if(kind==1)dense<1,true>(x,y);
   if(kind==2)i8<1>(xi,y);
   if(kind==3)run_q2(*data_,xi,y,N);
 }else{
   if(kind==0)dense<32,false>(x,y);
   if(kind==1)dense<32,true>(x,y);
   if(kind==2)i8<32>(xi,y);
   if(kind==3)vnni<32,8>(*data_,xi,y,N);
 }
}

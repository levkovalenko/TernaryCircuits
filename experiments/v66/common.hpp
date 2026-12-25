#pragma once
#include "../v46/common.hpp"
namespace tc17 {
#include "wide.hpp"
#include "fused.hpp"
#include "tensor.hpp"
}
using namespace std;
static void ref66(const Seven42 *t,int rows,int ng,const block_q8_0 *q,float **y,int n){
    for(int b=0;b<n;b++) fill_n(y[b],rows,0.f);
    int nt=rows/16;
    for(int b=0;b<n;){
        int k=b+32<=n?32:b+16<=n?16:1;
        for(int g=0;g<ng;g++){
            auto w=t+g*nt;
            auto a=q+b*4*ng+4*g;
            if(k==32) fused46<2>(w,nt,a,4*ng,y+b,k);
            else if(k==16) seven42<16>(w,nt,a,4*ng,y+b);
            else seven42<1>(w,nt,a,4*ng,y+b);
        }
        b+=k;
    }
}

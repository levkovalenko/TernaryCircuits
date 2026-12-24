#include "hybrid.hpp"
#include "vnni.hpp"
static void pack39(void *dest,const uint8_t *src,int rows,int ng,Route39 route){
    GGML_ASSERT(rows%32==0);
    for(int r=0;r<rows;r++) for(int g=0;g<ng;g++){
        const auto p=src+(size_t(r)*ng+g)*28;
        uint8_t u[128];
        unpack(p,u);
        size_t i=(size_t(g)*rows+r)/16;
        int j=r%16;
        if(route==HYBRID39){
            auto &t=static_cast<Hybrid39 *>(dest)[i];
            encode39(t,j,u);
            t.scale[j]=get(p+26);
        } else if(route==FAST35 || route==JOINT38){
            auto &t=static_cast<Packed35 *>(dest)[i/2];
            for(int h=0;h<4;h++) encode35(t.code[h],r%32,u+32*h);
            t.scale[r%32]=get(p+26);
        } else {
            auto &t=static_cast<Tile *>(dest)[i];
            for(int l=0;l<32;l++) t.code[64*(l/4)+4*j+l%4]=u[l]+4*u[l+32]+16*u[l+64]+64*u[l+96];
            t.scale[j]=get(p+26);
        }
    }
}
template<int N> static void route39(Route39 route,const void *w,int rows,int ng,const block_q8_0 *q,float **y){
    int nt=rows/16;
    for(int j=0;j<N;j++) std::fill(y[j],y[j]+rows,0.f);
    if(route==HYBRID39){
        for(int g=0;g<ng;g++) hybrid39<N>(static_cast<const Hybrid39 *>(w)+g*nt,nt,q+4*g,4*ng,y);
    } else if(route==BLOCK25 && N==5){
        for(int g=0;g<ng;g++) multi25<N>(static_cast<const Tile *>(w)+g*nt,nt,q+4*g,4*ng,y);
    } else for(int j=0;j<N;j++){
        Part22 p={static_cast<const Dense22 *>(w),y[j],nt};
        for(int g=0;g<ng;g++){
            auto a=q+4*(j*ng+g);
            if(route==FAST35) group35<false>(&p,1,a,g);
            else if(route==JOINT38) group35<false,false,true>(&p,1,a,g);
            else planes(static_cast<const Tile *>(w)+g*nt,a,y[j],0,nt);
        }
    }
}

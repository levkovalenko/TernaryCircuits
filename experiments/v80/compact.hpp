#pragma once
#include "tile.hpp"

// Keep the GGML allocation at its native 28 B/group minimum. The dictionary
// occupies the beginning of the spare byte per group after the tiles.
static size_t pack80(void *dest,const uint8_t *src,int rows,int ng){
    size_t n=size_t(rows)*ng;
    GGML_ASSERT(rows%16==0 && n>=8194);
    auto tiles=static_cast<Tile74 *>(dest);
    auto dict=reinterpret_cast<uint16_t *>(tiles+n/16);
    std::vector<int> index(65536,-1);
    int count=0;
    for(int r=0;r<rows;r++) for(int g=0;g<ng;g++){
        const auto p=src+28*(size_t(r)*ng+g);
        uint8_t u[128];
        unpack(p,u);
        uint16_t scale=get(p+26);
        if(index[scale]<0){
            GGML_ASSERT(count<4096);
            index[scale]=count;
            dict[++count]=scale;
        }
        pack74(tiles[g*(rows/16)+r/16],r%16,u,index[scale]);
    }
    dict[0]=count;
    return 27*n+2*(count+1);
}

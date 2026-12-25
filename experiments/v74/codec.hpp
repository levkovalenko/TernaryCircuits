#pragma once
#include <cassert>
#include <cstdint>
#include <cstring>

// Four 51-bit base-3 integers, three scale bits each. Little-endian.
struct Word74 { uint8_t bytes[27]; };
static_assert(sizeof(Word74)==27);
inline Word74 encode74(const uint8_t *u, unsigned index){
    assert(index<4096);
    Word74 out{};
    uint64_t carry=0;
    for(int h=0;h<4;h++){
        uint64_t w=0;
        for(int k=31;k>=0;k--) w=w*3+u[32*h+k];
        w|=uint64_t((index>>(3*h))&7)<<51;
        const int offset=54*h, shift=offset%8;
        const uint64_t bits=carry|(w<<shift);
        const int count=(shift+54)/8;
        memcpy(out.bytes+offset/8,&bits,count);
        carry=bits>>(count*8);
    }
    assert(!carry);
    return out;
}
inline unsigned decode74(const Word74 &word,uint8_t *u){
    unsigned index=0;
    for(int h=0;h<4;h++){
        const int offset=54*h, shift=offset%8;
        uint64_t w=0;
        memcpy(&w,word.bytes+offset/8,(shift+54+7)/8);
        w>>=shift;
        index|=((w>>51)&7)<<(3*h);
        w&=(uint64_t(1)<<51)-1;
        for(int k=0;k<32;k++){
            u[32*h+k]=w%3;
            w/=3;
        }
        assert(!w);
    }
    return index;
}

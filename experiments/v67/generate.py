"""Generate candidates with shorter mask lifetimes. Keep the V66 tensor layout."""
from pathlib import Path
src=(Path(__file__).resolve().parents[1]/'v66/tensor.hpp').read_text()
a=src.index('template<int B,bool Rev,bool Fuse> static inline void update66')
b=src.index('struct Scratch66')
c=src.index('template<int B,bool Rev,bool Fuse,int Stripe>')
body=src[a:b].replace('update66','update67').replace('bool Fuse>','int Unroll>')
body=body.replace('#pragma GCC unroll 4','_Pragma("GCC unroll 1")')
body=body.replace('if constexpr(Fuse) asm','if constexpr(Unroll==1) asm')
tail=src[c:].replace('bool Fuse','int Unroll').replace('tensor66','tensor67').replace('update66<B,Rev,Fuse>','update67<B,Rev,Unroll>')
print('#pragma once\n#include "tensor.hpp"')
print(body+tail)

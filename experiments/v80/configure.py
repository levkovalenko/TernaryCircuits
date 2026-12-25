"""Combine the V74 tile decoder with the V67 prefill schedule."""
from pathlib import Path
import shutil
import subprocess
import sys

here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
dst=tree/'ggml/src/ggml-cpu'
subprocess.run([sys.executable,here.parent/'v70/configure.py',tree],check=True)
shutil.copy(here.parent/'v74/tile.hpp',dst)
shutil.copy(here/'compact.hpp',dst)

def replace(path,old,new):
    s=path.read_text()
    assert s.count(old)==1,old
    path.write_text(s.replace(old,new))

replace(dst/'dispatch.hpp','r==SEVEN42?30','r==SEVEN42?28')
p=dst/'tc17.hpp'
replace(p,'pack39(t->data,static_cast<const uint8_t *>(data),m,ng,route);',
        r'''GGML_ASSERT(route==SEVEN42);
            size_t used=pack80(t->data,static_cast<const uint8_t *>(data),m,ng);
            fprintf(stderr,"USE80,%s,%zu\n",t->name,used);''')
p.write_text('#include <cassert>\n'+p.read_text())

# Share the V74 inverse exactly. Only the final digit lookup changes basis.
tile=(dst/'tile.hpp').read_text()
a=tile.index('        auto id=_mm512_setzero_si512()')
b=tile.index('            #pragma GCC unroll 4',a)
decoder=tile[a:b].replace('t[r].','t.').replace('auto w=', 'w[k]=')
assert 'w[k]=_mm512_permutex2var_epi8' in decoder
expand='''#include "compact.hpp"
static inline __m512 expand80(const Tile74 &t,const uint16_t *dict,__m512i *w){
        static constexpr Basis66<true> basis{};
        auto lo=_mm512_load_si512(basis.lut),hi=_mm512_load_si512(basis.lut+64);
'''+decoder+'''        }
        auto s=_mm512_srli_epi32(_mm512_i32gather_epi32(id,dict,2),16);
        return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(s));
}'''
p=dst/'schedule.hpp'
p.write_text(p.read_text().replace('Seven42','Tile74'))
replace(p,'#include "tensor.hpp"','#include "tensor.hpp"\n'+expand)
replace(p,'const Tile74 &t,const Inputs66','const Tile74 &t,const uint16_t *dict,const Inputs66')
replace(p,'''    unpack66<Rev>(t,w);
    const auto weight_scale=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t.scale));''',
        '''    static_assert(Rev);
    const auto weight_scale=expand80(t,dict,w);''')
replace(p,'int nt=rows/16;','''int nt=rows/16;
    auto dict=reinterpret_cast<const uint16_t *>(t+size_t(nt)*ng);''')
replace(p,'t[g*nt+r+j],s.inputs','t[g*nt+r+j],dict,s.inputs')

p=dst/'apply.hpp'
s=p.read_text()
a=s.index('        const char *name=')
b=s.index('        GGML_ASSERT(params->wsize',a)
s=s[:a]+'''        int n=std::min<int>(128,x->ne[1]-b);
        int lanes=n==1?1:((n+3)/4)*4;
'''+s[b:]
a=s.index('        if(tensor){')
b=s.index('        b+=n;',a)
p.write_text(s[:a]+'''        auto tiles=static_cast<const Tile74 *>(w->data);
        if(n>1){
            tensor67<4,true,1,32>(tiles,rows,ng,q,y,lanes);
        }else{
            auto dict=reinterpret_cast<const uint16_t *>(tiles+size_t(nt)*ng);
            std::fill_n(y[0],rows,0.f);
            for(int g=0;g<ng;g++) vector74(tiles+g*nt,nt,dict,q+4*g,y[0]);
        }
'''+s[b:])

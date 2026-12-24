from pathlib import Path
src=(Path(__file__).resolve().parents[1]/"v33/split.hpp").read_text()
s=src[src.index("static __attribute__((noinline)) void group33"):]
s=s.replace("void group33","void group35").replace("Small33 lut[4][8];",
    "constexpr int stride=Direct?288:96;\n    alignas(64) int16_t lut[4][4*stride];")
s=s.replace("k<8;k++) prepare33(lut[h][k],a[h].qs+4*k);","""k<4;k++) {
        auto t=lut[h]+k*stride;
        if constexpr(Direct) make34<false>(t,a[h].qs+8*k);
        else make35(t,a[h].qs+8*k);
    }""")
s=s.replace("auto p=mat.w+size_t(g)*mat.tiles;","""auto p=mat.w;
        auto q=reinterpret_cast<const Packed35 *>(mat.w);
        if constexpr(Old) p+=size_t(g)*mat.tiles;
        else q+=size_t(g)*(mat.tiles/2);""")
s=s.replace("auto s=sum33(p+base+r,lut[h],h);","""__m512i s;
                    if constexpr(Old) s=old35(p+base+r,lut[h],h);
                    else s=sum35<Direct>(q[(base+r)/2].code[h],lut[h]);""")
s=s.replace("p[base+r].scale","Old?p[base+r].scale:q[(base+r)/2].scale+16*(r%2)")
assert "prepare33" not in s and "sum33" not in s
print("template<bool Direct,bool Old=false>\n"+s)

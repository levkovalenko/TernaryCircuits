"""Share V33 traversal and floating-point reduction to isolate index changes."""
from pathlib import Path
src=(Path(__file__).resolve().parents[1]/"v33/split.hpp").read_text()
s=src[src.index("static __attribute__((noinline)) void group33"):]
s=s.replace("void group33","void group34").replace("Small33 lut[4][8];",
    "constexpr int stride=Three?96:288;\n    alignas(64) int16_t lut[4][4*stride];")
s=s.replace("k<8;k++) prepare33(lut[h][k],a[h].qs+4*k);","k<4;k++) make34<Three>(lut[h]+k*stride,a[h].qs+8*k);")
s=s.replace("sum33(","sum34<Three>(")
assert "prepare33" not in s and "sum33" not in s
print("template<bool Three>\n"+s)

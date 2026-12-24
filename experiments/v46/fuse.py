"""Generate the memory-broadcast variant for the same inner loop."""
from pathlib import Path
src=(Path(__file__).parent/'wide.hpp').read_text()
a=src.index('template<int B>')
src=src[a:].replace('wide46','fused46')
old='z[j]=_mm512_dpbusd_epi32(z[j],plane,_mm512_set1_epi32(v[j].x[k]));'
assert src.count(old)==1
print(src.replace(old,'asm("vpdpbusd %2%{1to16%}, %1, %0" : "+v"(z[j]) : "v"(plane),"m"(v[j].x[k]));'))

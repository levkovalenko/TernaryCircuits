"""Generate a natural-radix 3+2+3 control to isolate recoding from regrouping."""
from pathlib import Path
src=(Path(__file__).resolve().parents[1]/"v34/partition.hpp").read_text()
s=src[src.index("template<bool Three> static inline void make34"):]
s=s.replace("make34","make323").replace("part34","part323").replace("sum34","sum323")
s=s.replace("full34<3>(t+32,x+3);full34<2>(t+64,x+6);","full34<2>(t+32,x+3);full34<3>(t+64,x+5);")
s=s.replace("_mm512_set1_epi16(2877)),5","_mm512_set1_epi16(8631)),5")
s=s.replace("_mm512_mullo_epi16(h,_mm512_set1_epi16(27))","_mm512_mullo_epi16(h,_mm512_set1_epi16(9))")
g=Path("cache/group34.hpp").read_text().replace("make34","make323").replace("sum34","sum323").replace("group34","control323")
print(s+g.replace("template<bool Three>","template<bool Three=true>"))

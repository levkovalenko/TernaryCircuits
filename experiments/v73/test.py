"""Adapt the independent V17 reference test to the two new decoders."""
from pathlib import Path
p=Path(__file__).resolve().parents[1]
src=(p/'v47/test.cpp').read_text()
a=src.index('                if(k==1) single47')
b=src.index('            }else{',a)
src=src[:a]+'''                if(k==1) split73<true>(w,nt,a,*y);
                if(k==2) split73<false>(w,nt,a,*y);
'''+src[b:]
src=src.replace('N==1?5:3','3').replace('"single.hpp"','"triple73.hpp"')
src=src.replace('../v46/','../../v46/')
print(src)

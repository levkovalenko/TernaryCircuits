"""Second sweep over the same inputs and actual matrix shapes."""
from pathlib import Path
src=(Path(__file__).parent/'sweep.cpp').read_text()
src=src.replace('#include "wide.hpp"', '#include "wide.hpp"\n#include "fused.hpp"')
src=src.replace('16,32,64,32,64,32','16,32,64,32,64,32,128').replace('4,4,4,8,8,2','4,4,4,8,8,2,4')
src=src.replace('wide46<','fused46<').replace('int p=0;p<13','int p=0;p<9')
src=src.replace('int i=(p*5+4*r)%13;', 'int ids[]={0,1,2,7,8,9,10,12,13}; int i=ids[(p*5+4*r)%9];')
src=src.replace('4500000000LL','11000000000LL')
print(src)

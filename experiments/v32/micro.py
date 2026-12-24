"""Generate v31's timer with four interleaved constructors."""
from pathlib import Path
src=(Path(__file__).resolve().parents[1]/"v31/micro.cpp").read_text()
src=src.replace('#include "common.hpp"','#include "common.hpp"\n#include "stream.hpp"\n#include "recycle.hpp"')
src=src.replace('RUN(28)\nRUN(29)\nRUN(30)\n','')
src=src.replace('arithmetic,run28,run29,run30,run31','arithmetic,run31,stream32,recycle32')
src=src.replace('"arith8","bdd","aig","xag","lut3"','"arith8","lut31","stream32","recycle32"')
src=src.replace('r<5','r<8').replace('p<5','p<4').replace('(p+2*r)%5','(p+r)%4')
print(src)

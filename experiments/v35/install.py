"""Install compatible pairs in an isolated V33 build. Never switch weight layouts at runtime."""
from pathlib import Path
import subprocess
import sys
import shutil

here=Path(__file__).resolve().parent
tree=Path(sys.argv[1]).resolve()
src=tree/"ggml/src/ggml-cpu"
subprocess.run([sys.executable,here.parent/"v33/install.py",tree],check=True)
subprocess.run(["bash",here/"headers.sh"],check=True)
for path in [here.parent/"v34/partition.hpp",here/"cache/group34.hpp",here/"fields.hpp",here/"cache/group35.hpp"]:
    shutil.copyfile(path,src/path.name)

def patch(file,a,b):
    f=src/file
    s=f.read_text()
    if s.count(a)!=1:
        raise ValueError(a)
    f.write_text(s.replace(a,b))

patch("tc17.hpp",'!strcmp(s,"split33")','!strcmp(s,"split33") || !strcmp(s,"radix34") || !strcmp(s,"direct35") || !strcmp(s,"fast35")')
patch("kernels.hpp",'#include "split.hpp"','''#include "split.hpp"
#include "partition.hpp"
#include "group34.hpp"
#include "fields.hpp"
#include "group35.hpp"''')
patch("runtime.hpp","    auto * src=static_cast<const uint8_t *>(data);",'''    auto * src=static_cast<const uint8_t *>(data);
    const char *layout=std::getenv("TC17");
    if(kind==W20 && (!strcmp(layout,"direct35") || !strcmp(layout,"fast35"))) {
        GGML_ASSERT(rows%32==0);
        auto dst=static_cast<Packed35 *>(t->data);
        for(int b=0;b<rows;b+=32) for(int g=0;g<ng;g++){
            auto &tile=dst[(size_t(g)*rows+b)/32];
            for(int j=0;j<32;j++){
                const auto p=src+(size_t(b+j)*ng+g)*28;
                alignas(64) uint8_t u[128];
                unpack(p,u);
                tile.scale[j]=get(p+26);
                for(int h=0;h<4;h++) encode35(tile.code[h],j,u+32*h);
            }
        }
        registry22().weights.push_back({t->name,rows,ng,t->data,{},family22(t->name)});
        return 0;
    }''')
patch("runtime.hpp","    const bool stream=","""    const char *variant=std::getenv("TC17");
    const bool fast=kind==W20 && !strcmp(variant,"fast35");
    const bool direct=kind==W20 && !strcmp(variant,"direct35");
    const bool radix=kind==W20 && !strcmp(variant,"radix34");
    const bool stream=""")
patch("runtime.hpp","                    if(split) group33","""                    if(fast) group35<false>(parts,count,a,g);
                    else if(direct) group35<true>(parts,count,a,g);
                    else if(radix) group34<true>(parts,count,a,g);
                    else if(split) group33""")

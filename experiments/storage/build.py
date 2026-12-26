"""Derive exact V57 and V80 codecs from the pinned experiments, relink privately."""
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0,"../node_profile")
from instrument import replace
sys.path.insert(0,"../v57")
from search import body, solutions

TEST="--test" in sys.argv
OUT=Path("cache/bounds" if TEST else "cache/lib").resolve()


def codecs(src):
    # Mirror v57/configure.py using the checked-in search result.
    params=tuple(map(int,Path("../v57/out/search.txt").read_text().splitlines()[-1].split()[1:]))
    assert params==(87,754,0) and params in solutions()
    pair=Path("../v49/pair.hpp").read_text().replace("81*digit(1)","87*digit(1)")
    a=pair.index("    // b=floor")
    (OUT/"pair.hpp").write_text(pair[:a]+body(*params)+pair[pair.index("\n}",a):])
    (OUT/"all49.hpp").write_bytes(subprocess.check_output([sys.executable,"../v49/generate.py"]))
    # The V80 generator edits a V70 tree. Replay just its schedule and apply
    # edits in the private directory, avoiding changes to the reference.
    for name in ("tile.hpp","compact.hpp"):
        p=Path("../v74" if name=="tile.hpp" else "../v80")/name
        (OUT/name).write_bytes(p.read_bytes())
    for name in ("apply.hpp","schedule.hpp"):
        s=(src/name).read_text()
        if name=="apply.hpp":
            s=replace(s,'#include "pick.hpp"\n','')
            s=replace(s,'        if(!strcmp(name,"adaptive")) name=pick71(rows,ng,x->ne[1]);\n','')
        (OUT/name).write_text(s)
    generator=Path("../v80/configure.py").read_text()
    patch=generator[generator.index("# Share the V74 inverse"):]
    def edit(path,old,new):
        path.write_text(replace(path.read_text(),old,new))
    exec(compile(patch,"../v80/configure.py","exec"),{"dst":OUT,"replace":edit})
    sched=(OUT/"schedule.hpp").read_text()
    # Keep both the V71 and V80 kernels in this translation unit.
    for before,after in [("update67","update80"),("tensor67","tensor80")]:
        sched=sched.replace(before,after)
    (OUT/"schedule80.hpp").write_text(sched)
    (OUT/"schedule.hpp").unlink()
    apply=(OUT/"apply.hpp").read_text().replace("apply39","apply80").replace("tensor67","tensor80")
    apply=apply[apply.index("static bool apply80"):]
    apply=replace(apply,"ggml_tensor *op){","ggml_tensor *op,const void *packed){")
    apply=replace(apply,"static_cast<const Tile74 *>(w->data)","static_cast<const Tile74 *>(packed)")
    (OUT/"apply80.hpp").write_text(apply)
    (OUT/"apply.hpp").unlink()
    # V42 arithmetic with pre-expanded SIMD bytes and FP32 scales.
    k=subprocess.check_output([sys.executable,"../v42/generate.py"],text=True)
    k=k.replace("Seven42","Expanded").replace("seven42","cached42")
    k=replace(k,"expand42(t[r],w);","memcpy(w,t[r].planes,sizeof w);")
    k=replace(k,"finish22(y[b]+16*r,dot,t[r].scale);",
              "auto dest=y[b]+16*r; _mm512_storeu_ps(dest,_mm512_fmadd_ps(dot,_mm512_loadu_ps(t[r].scale),_mm512_loadu_ps(dest)));")
    (OUT/"cached42.hpp").write_text(k)


def build(root):
    OUT.mkdir(exist_ok=True,parents=True)
    src=root/"ggml/src/ggml-cpu"
    base=root/"build/ggml/src"
    obj=base/"CMakeFiles/ggml-cpu.dir"
    codecs(src)
    t=(src/"tc17.hpp").read_text()
    t=replace(t,'#include "dispatch.hpp"','#include "dispatch.hpp"\n#include "policy.hpp"')
    t=replace(t,'*bytes44(select39(w->ne[1],w->ne[0]/128))','*storage_width(w)')
    t=replace(t,'#include "apply.hpp"','#include "apply.hpp"\n#include "storage.hpp"')
    t=replace(t,'pack39(t->data,static_cast<const uint8_t *>(data),m,ng,route);',
              'GGML_ASSERT(route==SEVEN42); store_weights(t,static_cast<const uint8_t *>(data),m,ng);')
    t=replace(t,'if(custom39()) return apply39(params,op);','if(custom39()) return execute_weights(params,op);')
    (OUT/"tc17.hpp").write_text(t)
    cpp=(src/"repack.cpp").read_text()
    cpp=replace(cpp,'#include "tc17.hpp"','''#include <cassert>
#include <map>
#include <memory>
#include <sys/mman.h>
#include <unistd.h>
#include <chrono>
#include <vector>
#include "tc17.hpp"
extern "C" __attribute__((visibility("default"))) void tc_budgets(const char *);
extern "C" void tc_budgets(const char *tag){tc17::observe_bank(tag);}''')
    if TEST:
        cpp+='\n#include "bounds.hpp"\n'
    unit=OUT/"repack.cpp"
    unit.write_text(cpp)
    flags=dict(s.split(" = ",1) for s in (obj/"flags.make").read_text().splitlines() if " = " in s)
    args=[a for k in ("CXX_DEFINES","CXX_INCLUDES","CXX_FLAGS") for a in shlex.split(flags[k])]
    target=str(unit)+".o"
    subprocess.run(["c++","-I",str(OUT),"-I",str(Path.cwd()),*args,"-c",str(unit),"-o",target],cwd=base,check=True)
    link=[a for a in shlex.split((obj/"link.txt").read_text()) if not a.startswith("-Wl,--dependency-file")]
    link[link.index("-o")+1]=str(OUT/"libggml-cpu.so.0")
    link[link.index("CMakeFiles/ggml-cpu.dir/ggml-cpu/repack.cpp.o")]=target
    subprocess.run(link,cwd=base,check=True)


if __name__=="__main__":
    build(Path(sys.argv[1]).resolve())

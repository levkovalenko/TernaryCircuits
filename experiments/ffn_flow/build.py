"""Add a single-worker FFN path in a private CPU library. Keep V71 intact."""
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"node_profile"))
from instrument import replace


def build(root):
    src = root/"ggml/src/ggml-cpu"
    base = root/"build/ggml/src"
    obj = base/"CMakeFiles/ggml-cpu.dir"
    out = Path("cache/flow").resolve()
    out.mkdir(exist_ok=True,parents=True)
    flags = dict(s.split(" = ",1) for s in (obj/"flags.make").read_text().splitlines() if " = " in s)
    link = [s for s in shlex.split((obj/"link.txt").read_text()) if not s.startswith("-Wl,--dependency-file")]
    link[link.index("-o")+1] = str(out/"libggml-cpu.so.0")

    def unit(name,lang,compiler,text):
        p = out/name
        p.write_text(text)
        target = str(p)+".o"
        args = [a for k in ("DEFINES","INCLUDES","FLAGS") for a in shlex.split(flags[f"{lang}_{k}"])]
        subprocess.run([compiler,"-I",str(Path.cwd()),*args,"-c",str(p),"-o",target],cwd=base,check=True)
        link[link.index("CMakeFiles/ggml-cpu.dir/ggml-cpu/"+name+".o")] = target

    c = (src/"ggml-cpu.c").read_text()
    old = "        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);"
    c = replace(c,old,'''        extern int tc_flow(const struct ggml_cgraph *, int, struct ggml_compute_params *,
                           void (*)(struct ggml_compute_params *, struct ggml_tensor *));
        int skip = 0;
        if (params.nth == 1 && !params.use_ref && node->op == GGML_OP_MUL_MAT &&
            node->ne[0] == 17408 && node->src[0]->type == GGML_TYPE_PTQ1_0) {
            skip = tc_flow(cgraph, node_n, &params, ggml_compute_forward);
        }
        const int n_fused = skip ? skip : ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);''')
    unit("ggml-cpu.c","C","cc",c)
    (out/"tc17.hpp").write_bytes((src/"tc17.hpp").read_bytes())
    # Capture actual Q8_0 blocks inside the original down projection for the oracle.
    apply = (src/"apply.hpp").read_text()
    apply = replace(apply,"        int nt=rows/16;",'''        if (tc_capture && ng==136 && rows==5120)
            memcpy(tc_capture+4*b*ng,q,size_t(4)*ng*n*sizeof(*q));
        int nt=rows/16;''')
    (out/"apply.hpp").write_text(apply)
    cpp = (src/"repack.cpp").read_text()
    cpp = replace(cpp,'#include "tc17.hpp"','''static block_q8_0 *tc_capture;
#include "tc17.hpp"
#include "flow.hpp"''')
    unit("repack.cpp","CXX","c++",cpp)
    subprocess.run(link,cwd=base,check=True)
    driver = subprocess.check_output([sys.executable,"../aa/bench.py"],text=True)
    driver = replace(driver,"        mode=arm.c_str();",'''        mode=arm.c_str();
        if (setenv("TC_FFN",mode,1)) return 12;''')
    driver = replace(driver,"for(int j=0;j<16;j++) next=forward", 'for(int j=0;j<(arm=="probe"?1:16);j++) next=forward')
    Path("cache/flow.cpp").write_text(driver)


if __name__=="__main__":
    build(Path(sys.argv[1]).resolve())

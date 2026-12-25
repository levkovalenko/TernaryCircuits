"""Relink a private copy of the CPU backend. Never change either reference build."""
from pathlib import Path
import shlex
import subprocess
import sys


def replace(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected a single {old!r} in the pinned source")
    return text.replace(old, new)


def instrument(root: Path, name: str) -> None:
    src = root / "ggml/src/ggml-cpu"
    build = root / "build/ggml/src"
    obj = build / "CMakeFiles/ggml-cpu.dir"
    out = Path("cache", name).resolve()
    out.mkdir(exist_ok=True)
    flags = dict(s.split(" = ", 1) for s in (obj / "flags.make").read_text().splitlines() if " = " in s)
    link = [s for s in shlex.split((obj / "link.txt").read_text()) if not s.startswith("-Wl,--dependency-file")]
    link[link.index("-o") + 1] = str(out / "libggml-cpu.so.0")

    def compile_unit(unit: str, text: str, lang: str, compiler: str) -> None:
        local = out / unit
        local.write_text(text)
        target = str(local) + ".o"
        args = [arg for key in ("DEFINES", "INCLUDES", "FLAGS")
                for arg in shlex.split(flags[f"{lang}_{key}"])]
        subprocess.run([compiler, "-I", str(Path.cwd()), *args, "-c", str(local), "-o", target],
                       cwd=build, check=True)
        link[link.index("CMakeFiles/ggml-cpu.dir/ggml-cpu/" + unit + ".o")] = target

    c = (src / "ggml-cpu.c").read_text()
    hook = "static inline enum ggml_type ggml_cpu_vec_dot_type("
    c = replace(c, hook, '#include "hooks.h"\n' + hook)
    before = "        const int n_fused = ggml_cpu_try_fuse_ops("
    c = replace(c, before, "        GGML_ASSERT(params.nth == 1);\n        int64_t start_ns = tc_ns();\n" + before)
    after = "            ggml_compute_forward(&params, node);\n        }"
    c = replace(c, after, after + "\n        tc_node(node, n_fused, start_ns, tc_ns());")
    # Standard PTQ1_0 path. Exclude unrelated conversions from the Q8 subtotal.
    begin = "    if (src1->type != vec_dot_type) {\n        char * wdata = params->wdata;"
    c = replace(c, "UseGgmlGemm1:;\n#endif\n\n" + begin, "UseGgmlGemm1:;\n#endif\n\n" + begin + "\n        int64_t pack_ns = tc_ns();")
    end = "    #endif\n    }\n\n    if (ith == 0) {\n        // Every thread starts at ith"
    c = replace(c, end, """    #endif
        if (src0->type == GGML_TYPE_PTQ1_0 && vec_dot_type == GGML_TYPE_Q8_0)
            tc_quant(pack_ns, tc_ns());
    }

    if (ith == 0) {
        // Every thread starts at ith""")
    compile_unit("ggml-cpu.c", c, "C", "cc")
    if name == "leader_trace":
        # Quotes resolve tc17.hpp and apply.hpp from our private directory first.
        (out / "tc17.hpp").write_bytes((src / "tc17.hpp").read_bytes())
        cpp = (src / "repack.cpp").read_text()
        cpp = replace(cpp, '#include "tc17.hpp"', '#include "hooks.h"\n#include "tc17.hpp"')
        apply = (src / "apply.hpp").read_text()
        apply = replace(apply, "        float *y[128];", "        float *y[128];\n        int64_t pack_ns=tc_ns();")
        apply = replace(apply, "        int nt=rows/16;", "        tc_quant(pack_ns,tc_ns());\n        int nt=rows/16;")
        (out / "apply.hpp").write_text(apply)
        compile_unit("repack.cpp", cpp, "CXX", "c++")
    subprocess.run(link, cwd=build, check=True)
    bench = Path("cache/bench.cpp")
    text = replace(bench.read_text(), '#include "llama.h"', '#include "llama.h"\n#include "trace.hpp"')
    bench.write_text(replace(text, "        b.stop();", "        b.stop();\n        flush_events(prefix,run,pos);"))


if __name__ == "__main__":
    instrument(Path(sys.argv[1]).resolve(), sys.argv[2])

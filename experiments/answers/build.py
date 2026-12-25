"""Install just the two frozen decode branches into a private copy of V71."""
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected a single {old!r} in the pinned source")
    return text.replace(old, new)


def build(root):
    src = root / "ggml/src/ggml-cpu"
    objdir = root / "build/ggml/src"
    meta = objdir / "CMakeFiles/ggml-cpu.dir"
    out = Path("cache/backend").resolve()
    out.mkdir(exist_ok=True, parents=True)
    assert (src / "pick.hpp").read_bytes() == Path("../v71/out/pick.hpp").read_bytes()
    assert Path("../v83/out/policy.txt").read_text().splitlines()[-1] == "chosen 16"
    for path in ("../v79/dynamic.hpp", "../v83/energy.hpp"):
        shutil.copy(path, out)
    # Same prepare79 and eighth/energy kernels as V84. All prefill calls use V71.
    src17 = (src / "tc17.hpp").read_text()
    pack = "pack39(t->data,static_cast<const uint8_t *>(data),m,ng,route);"
    src17 = replace(src17, pack, pack + """
            prepare79(t->data,static_cast<const uint8_t *>(data),m,ng);""")
    (out / "tc17.hpp").write_text("#include <unordered_map>\n" + src17)
    apply = (src / "apply.hpp").read_text()
    call = "            route39<1>(route,w->data,rows,ng,q,y);"
    apply = replace(apply, call, """            if(x->ne[1]==1 && !strcmp(name,"energy") && strstr(w->name,".ffn_")){
                energy83(static_cast<const Seven42 *>(w->data),rows,ng,q,y[0]);
            }else if(x->ne[1]==1 && !strcmp(name,"eighth")){
                dynamic79(static_cast<const Seven42 *>(w->data),rows,ng,q,
                          (const float*)x->data,y[0],name,atoi(std::getenv("TC_EPOCH")));
            }else route39<1>(route,w->data,rows,ng,q,y);""")
    (out / "apply.hpp").write_text("""#include "dynamic.hpp"
static constexpr int cap83=16;
#include "energy.hpp"
""" + apply)
    repack = (src / "repack.cpp").read_text()
    if sys.argv[2:] == ["--file-backed"]:
        from backing import backed
        repack = backed(repack)
    elif sys.argv[2:]:
        raise ValueError(sys.argv[2:])
    (out / "repack.cpp").write_text(repack)
    flags = dict(s.split(" = ", 1) for s in (meta / "flags.make").read_text().splitlines() if " = " in s)
    args = [arg for key in ("DEFINES", "INCLUDES", "FLAGS")
            for arg in shlex.split(flags[f"CXX_{key}"])]
    target = str(out / "repack.cpp.o")
    subprocess.run(["c++", *args, "-c", str(out / "repack.cpp"), "-o", target],
                   cwd=objdir, check=True)
    link = [s for s in shlex.split((meta / "link.txt").read_text()) if not s.startswith("-Wl,--dependency-file")]
    link[link.index("-o") + 1] = str(out / "libggml-cpu.so.0")
    link[link.index("CMakeFiles/ggml-cpu.dir/ggml-cpu/repack.cpp.o")] = target
    subprocess.run(link, cwd=objdir, check=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())

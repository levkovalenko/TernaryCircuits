"""Private copies of the GGML allocator and four-arm CPU library. No source tree edits."""
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0,"../storage")
import build as codecs
from instrument import replace


def backing(root):
    out=Path("cache/backing").resolve()
    out.mkdir(exist_ok=True,parents=True)
    obj=(root/"build/ggml/src")
    files=obj/"CMakeFiles/ggml-base.dir"
    src=(root/"ggml/src/ggml-backend.cpp").read_text()
    marker="static void ggml_backend_cpu_buffer_free_buffer("
    src=replace(src,marker,'#include "backing.hpp"\n'+marker)
    src=replace(src,"ggml_aligned_free(buffer->context, buffer->size);","release16(buffer->context,buffer->size);")
    src=replace(src,"void * data = ggml_aligned_malloc(size);","void * data = arena16(size);")
    unit=out/"ggml-backend.cpp"
    unit.write_text(src)
    flags=dict(line.split(" = ",1) for line in (files/"flags.make").read_text().splitlines() if " = " in line)
    args=[a for key in ("CXX_DEFINES","CXX_INCLUDES","CXX_FLAGS") for a in shlex.split(flags[key])]
    target=str(unit)+".o"
    subprocess.run(["c++","-I",str(Path.cwd()),*args,"-c",str(unit),"-o",target],cwd=obj,check=True)
    link=[a for a in shlex.split((files/"link.txt").read_text()) if not a.startswith("-Wl,--dependency-file")]
    link[link.index("-o")+1]=str(out/"libggml-base.so.0")
    link[link.index("CMakeFiles/ggml-base.dir/ggml-backend.cpp.o")]=target
    subprocess.run(link,cwd=obj,check=True)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    if codecs.TEST:
        codecs.OUT.mkdir(parents=True,exist_ok=True)
        s=Path("policy.hpp").read_text()
        start=s.index("static Mode12 storage_mode()")
        end=s.index("static bool tail12",start)
        (codecs.OUT/"policy.hpp").write_text(s[:start]+
            "static Mode12 probe16;\nstatic Mode12 storage_mode(){return probe16;}\n"+s[end:])
    else:
        backing(root)
    codecs.build(root)

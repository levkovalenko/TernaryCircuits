"""Supply the profiler with private headers. Keep the two measurement passes separate."""
from pathlib import Path
import shutil
import sys
import subprocess
sys.path.insert(0,"../node_profile")
from instrument import instrument, replace


def prepare(root):
    cache=Path("cache")
    cache.mkdir(exist_ok=True)
    src=root/"ggml/src/ggml-cpu"
    assert (src/"pick.hpp").read_bytes()==Path("../v71/out/pick.hpp").read_bytes()
    shadow=cache/"src"
    private=shadow/"ggml/src/ggml-cpu"
    private.mkdir(parents=True,exist_ok=True)
    link=shadow/"build"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(root/"build",target_is_directory=True)
    for name in ("repack.cpp","ggml-cpu.c","tc17.hpp"):
        shutil.copy(src/name,private)
    if sys.argv[2:]==["--file-backed"]:
        sys.path.insert(0,"../answers")
        from backing import backed
        (private/"repack.cpp").write_text(backed((src/"repack.cpp").read_text()))
    elif sys.argv[2:]:
        raise ValueError(sys.argv[2:])
    marker="        if(lanes>n){"
    apply=replace((src/"apply.hpp").read_text(),marker,"""        static_assert(sizeof(block_q8_0)==34);
        if(record_inputs) tc_input(w,x,k,b,n,ng,q);
"""+marker)
    (private/"apply.hpp").write_text(apply)
    text=subprocess.check_output([sys.executable,"../aa/bench.py"],text=True)
    a=text.index('    std::ifstream plan(')
    b=text.index('    llama_free(ctx)',a)
    (cache/"bench.cpp").write_text(text[:a]+Path("driver.cpp").read_text()+text[b:])
    instrument(shadow.resolve(),"leader_trace")


if __name__=="__main__":
    prepare(Path(sys.argv[1]).resolve())

"""Add synchronous CPU dispatch and scheduler boundaries to node_profile."""
from pathlib import Path
import re
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "node_profile"))
from instrument import instrument, replace

# Positive IDs enter, negatives leave. 1 = nested backend, 2+ = scheduler.
FUNCTIONS = ["graph_compute_async", "sched_graph_compute_async", "sched_alloc_graph",
             "sched_synchronize", "sched_reset", "sched_split_graph", "sched_graph_compute",
             "sched_reserve", "sched_reserve_size"]


def build(root, name):
    instrument(root, name)
    src = root / "ggml/src"
    build_dir = root / "build/ggml/src"
    obj = build_dir / "CMakeFiles/ggml-base.dir"
    out = Path("cache", name).resolve()
    flags = dict(s.split(" = ", 1) for s in (obj / "flags.make").read_text().splitlines() if " = " in s)
    args = [a for k in ("CXX_DEFINES","CXX_INCLUDES","CXX_FLAGS") for a in shlex.split(flags[k])]
    text = (src / "ggml-backend.cpp").read_text()
    for i, fn in enumerate(FUNCTIONS, 1):
        pattern = rf"^(?:enum ggml_status|void|bool) ggml_backend_{fn}\(.*\) \{{"
        (signature,) = re.findall(pattern, text, re.MULTILINE)
        text = replace(text, signature, signature + f"\n    TcScope tc_scope({i});")
    unit = out / "ggml-backend.cpp"
    unit.write_text('''extern "C" void tc_edge(int);
struct TcScope {
    int id;
    explicit TcScope(int key): id(key) { tc_edge(id); }
    ~TcScope() { tc_edge(-id); }
};
''' + text)
    target = str(unit) + ".o"
    subprocess.run(["c++", "-I", str(src), *args, "-c", str(unit), "-o", target],
                   cwd=build_dir, check=True)
    link = [s for s in shlex.split((obj / "link.txt").read_text()) if not s.startswith("-Wl,--dependency-file")]
    link[link.index("-o") + 1] = str(out / "libggml-base.so.0")
    link[link.index("CMakeFiles/ggml-base.dir/ggml-backend.cpp.o")] = target
    subprocess.run(link, cwd=build_dir, check=True)
    bench = Path("cache/bench.cpp")
    text = replace(bench.read_text(), "        a.start();", "        active=true;\n        a.start();")
    bench.write_text(replace(text, "        b.stop();", """        b.stop();
        active=false;
        flush_scopes(prefix,run,pos,a.wall,b.wall);"""))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), sys.argv[2])

"""Isolate token blocking by disabling sibling grouping in one v25 path."""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
build = Path(sys.argv[1]).resolve()
src = build / "ggml/src/ggml-cpu"
subprocess.run([sys.executable, here.parent / "v25/install.py", build], check=True)
header = src / "tc17.hpp"
s = header.read_text()
assert s.count("SHARE25, BLOCK25 };") == 1
s = s.replace("SHARE25, BLOCK25 };", "SHARE25, BLOCK25, SOLO27 };")
s = s.replace('if (!strcmp(s,"block"))', 'if (!strcmp(s,"solo")) return SOLO27;\n        if (!strcmp(s,"block"))')
header.write_text(s)
shared = src / "shared.hpp"
s = shared.read_text()
for old, new in [
    ("f=cur->family", "f=(kind==SOLO27?-1:cur->family)"),
    ("kind==BLOCK25 &&", "kind!=SHARE25 &&"),
    ("""        GGML_ASSERT(reg.built==257 && reg.hits==144);
        for(auto &v:reg.weights) GGML_ASSERT(v.pending.empty());
        fprintf(stderr,"TC25 calls=401 built=257 reused=144\\n");""",
     """        for(auto &v:reg.weights) GGML_ASSERT(v.pending.empty());
        if(kind==SOLO27) {
            GGML_ASSERT(reg.built==401 && reg.hits==0);
            fprintf(stderr,"TC27 calls=401 built=401 reused=0\\n");
        } else {
            GGML_ASSERT(reg.built==257 && reg.hits==144);
            fprintf(stderr,"TC25 calls=401 built=257 reused=144\\n");
        }"""),
]:
    assert s.count(old) == 1
    s = s.replace(old, new)
shared.write_text(s)

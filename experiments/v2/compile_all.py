"""Generate and assemble both static projections. Temporary sources stay per worker."""

import io
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

from emit import generate
from vectorize import main as vectorize
from verify import read_graph

OUT = Path("compiled")


def worker(i):
    g, _ = read_graph(Path(f"results/best{i:02}.npz"))
    with tempfile.TemporaryDirectory() as td:
        s = Path(td) / "scalar.s"
        v = Path(td) / "vector.s"
        buf = io.StringIO()
        with s.open("w") as fp, redirect_stdout(buf):
            generate(g, fp)
        vectorize(s, v)
        for tag, path, base in [("s", s, "gate0"), ("v", v, "gate32")]:
            path.write_text(path.read_text().replace(base, f"{tag}_gate_{i}"))
            subprocess.run(
                ["gcc", "-c", str(path), "-o", str(OUT / f"{tag}{i}.o")], check=True
            )
        return i, buf.getvalue().strip()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i, stats in pool.map(worker, range(40)):
            print(i, stats, flush=True)
    with (OUT / "symbols.h").open("w") as fp:
        for tag, bits in [("s", 32), ("v", 16)]:
            for i in range(40):
                print(
                    f'extern "C" void {tag}_gate_{i}(const int{bits}_t*,int{bits}_t*,int{bits}_t*);',
                    file=fp,
                )
            names = ",".join(f"{tag}_gate_{i}" for i in range(40))
            print(
                f"static decltype(&{tag}_gate_0) {tag}_ops[40] = {{ {names} }};",
                file=fp,
            )

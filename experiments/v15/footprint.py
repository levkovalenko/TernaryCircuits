"""Count operand references after routing elimination, using cached layer sizes."""
import argparse
import csv
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"out"


def generate(name):
    with (OUT/f"product-{name}.csv").open() as f:
        for r in csv.DictReader(f):
            b,k,g,h=int(r["block"]),r["kind"],int(r["group"]),int(r["height"])
            with np.load(HERE/f"cache/second-factor-{b}-{k}-{g:03d}-{h}.npz") as z:
                sizes=z["lengths"]
            assert len(sizes)==9
            initial=int(sum(sizes[:-2]))
            built=int(sum(sizes))-int(r["merged"])-int(r["dead"])
            m=int(r["widths"].split()[-1])
            base_refs=int(r["baseline"])+initial+m
            direct=int(r["ops"])+built+m
            assert direct<=int(r["nnz"])
            yield b,k,g,h,initial,built,base_refs,direct


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--holdout",action="store_true")
    args=cli.parse_args()
    name="holdout" if args.holdout else "block0"
    path=OUT/f"refs-{name}.csv"
    with path.with_suffix(".tmp").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("block kind group height initial built base_refs direct_refs".split())
        writer.writerows(generate(name))
    path.with_suffix(".tmp").replace(path)

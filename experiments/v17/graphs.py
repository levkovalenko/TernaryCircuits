"""Count exact binary operations in the programs constructed by tc17.hpp."""
import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE/"out"
FIELDS = "name rows groups nnz active width".split()


def extract():
    text = (HERE/"cache/circuit.log").read_text()
    rows = [line.split("TCROW,")[1].split(",") for line in text.splitlines() if "TCROW," in line]
    assert len(rows) == 401
    with (OUT/"matrices.csv").open("w") as f:
        csv.writer(f, lineterminator="\n").writerows([FIELDS, *rows])


def cost(row):
    name = row["name"]
    m, groups, nnz, active, width = (int(row[k]) for k in FIELDS[1:])
    assert width == (8 if m >= 6144 else 6)
    parts = [8]*4 if width == 8 else [5]*4+[6]*2
    assert sum(parts) == 32
    # Positive half of the dictionary, minus copies of the input coordinates.
    dictionary = groups*4*sum((3**d-1)//2-d for d in parts)
    n = m*groups
    assert active == 4*n
    kind = name.split(".")[-2]
    category = ("MLP" if kind.startswith("ffn_") else "head" if name == "output.weight"
                else "linear" if int(name.split(".")[1])%4 != 3 else "attention")
    return category, Counter(positions=n*128, baseline=nnz-active, dictionary=dictionary,
                             reduction=4*n*(len(parts)-1), combine=3*n,
                             circuit=dictionary+4*n*(len(parts)-1),
                             symbols=n*4*len(parts), packed=n*28, working=n*34)


def report():
    with (OUT/"matrices.csv").open() as f:
        rows = list(csv.DictReader(f))
    full = {"attn_q", "attn_k", "attn_v", "attn_output"}
    linear = {"attn_qkv", "attn_gate", "ssm_out"}
    names = {f"blk.{i}.{part}.weight" for i in range(64)
             for part in ({"ffn_up","ffn_gate","ffn_down"} | (full if i%4 == 3 else linear))}
    assert len(rows) == len(names)+1 and {r["name"] for r in rows} == names | {"output.weight"}
    stats = {k:Counter() for k in ("MLP","linear","attention","head","total")}
    mlp = [Counter() for _ in range(64)]
    for row in rows:
        kind, values = cost(row)
        stats[kind].update(values)
        stats["total"].update(values)
        if kind == "MLP":
            mlp[int(row["name"].split(".")[1])].update(values)
    assert stats["total"]["positions"] == 25598361600
    assert mlp[0]["baseline"]+mlp[0]["combine"] == 177647013
    for name,v in stats.items():
        print(name, " ".join(f"{k}={n}" for k,n in v.items()))
        a,b,c = (v[k] for k in ("baseline","circuit","combine"))
        print(f"  integer_ratio={a/b:.5f} including_scale_adds={a+c}/{b+c} ratio={(a+c)/(b+c):.5f}")
    ratios = [(v["baseline"]+v["combine"])/(v["circuit"]+v["combine"]) for v in mlp]
    print(f"MLP including scale adds, block 0: {mlp[0]['circuit']+mlp[0]['combine']}, "
          f"ratio range over 64 blocks {min(ratios):.5f}..{max(ratios):.5f}")


if __name__ == "__main__":
    import sys
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if "--extract" in sys.argv:
        extract()
    report()

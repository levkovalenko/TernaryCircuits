import csv
from pathlib import Path

def report():
    rows=list(csv.DictReader((Path(__file__).parent/"out/census.csv").open()))
    assert len(rows)==len(set(r["name"] for r in rows))==401
    def totals(label,items):
        def total(k):
            return sum(int(r[k]) for r in items)
        n,u,s=total("octets"),total("unique"),16*total("groups")
        print(f"{label:12} {len(items):3} matrices {s:6} slices {n:10} symbols {u:10} unique"
              f" repeated={100*(1-u/n):.5f}% density={100*u/(s*3281):.5f}%")
        return n,u
    n,u=totals("all",rows)
    assert n*8==25598361600
    for m in sorted(set(int(r["rows"]) for r in rows)):
        totals(str(m),[r for r in rows if int(r["rows"])==m])
    check=[r for r in rows if r["name"].startswith(tuple(f"blk.{b}.ffn_" for b in (0,31,63)))]
    assert totals("v19",check)==(100270080,29419171)
    print("zero symbols",sum(int(r["constant"]) for r in rows))
    print("full slices",sum(int(r["full_slices"]) for r in rows))
    print("13-bit references",13*n//8,"scales",n//8,"bytes together",14*n//8)

if __name__=="__main__":
    report()

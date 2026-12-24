"""Exact per-group choice over the measured alternatives, with an explicit proxy cost."""
from fractions import Fraction
from audit_tables import OUT,read,key


def candidates(name):
    footprint={(*key(r),int(r["height"])):r for r in read(OUT/("refs-"+name))}
    result={}
    for r in read(OUT/("product-"+name)):
        item=key(r)
        h=int(r["height"])
        f=footprint[(*item,h)]
        cleaned=int(r["baseline_merged"])+int(r["baseline_dead"])
        group=result.setdefault(item,{})
        group[0]=int(r["baseline"])-cleaned,int(f["base_refs"])-2*cleaned
        group[h]=int(r["ops"]),int(f["direct_refs"])
    return result


def choose(plans,price):
    """Minimize adds + price * direct references, tie break by refs then label."""
    counts={0:0,7:0,8:0}
    cost=refs=0
    for group in plans:
        h=min(group,key=lambda t:(group[t][0]*price.denominator+group[t][1]*price.numerator,
                                  group[t][1],t))
        counts[h]+=1
        cost+=group[h][0]
        refs+=group[h][1]
    return counts,cost,refs


if __name__=="__main__":
    plans={**candidates("block0.csv"),**candidates("holdout.csv")}
    print("block price v12_clean h7 h8 adds refs")
    for b in (0,31,63):
        groups=[v for k,v in plans.items() if k[0]==b]
        assert len(groups)==176 and all(set(g)=={0,7,8} for g in groups)
        for price in ("0","0.25","0.5","0.53","0.55","0.6","0.75","1"):
            counts,cost,refs=choose(groups,Fraction(price))
            print(b,price,*counts.values(),cost,refs)

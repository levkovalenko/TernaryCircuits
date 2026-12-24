import csv


def table(name):
    with open(name) as f:
        return list(csv.DictReader(f))


def total(rows, k):
    return sum(int(r[k]) for r in rows)


def show():
    old = table("old.csv")
    graph = table("results/check.csv")
    check = table("results/search.csv")
    assert len(old) == 40 and len(graph) == 80 and len(check) == 80
    print(
        "old joint", total(old, "joint"), "max live", max(int(r["live"]) for r in old)
    )
    for mode in ("all", "q32"):
        rows = [r for r in graph if r["mode"] == mode]
        print(
            mode,
            [(k, total(rows, k)) for k in ("ops", "saving", "dictionary", "naive")],
            "peak bound",
            max(int(r["stream_bound"]) for r in rows),
            "depths",
            set(r["depth"] for r in rows),
        )
        assert all(r["depth"] == r["lower_depth"] for r in rows)
    print("largest component", max(int(r["max_component"]) for r in check))
    for f, k in [("down", "depth7_ops"), ("pruned", "ops")]:
        dd = table("results/" + f + ".csv")
        assert len(dd) == 272
        cost = []
        for name in ("8", "mixed"):
            r = [v for v in dd if v["width"] == name]
            cost.append(total(r, k))
            print(f, name, cost[-1], total(r, "splits"), "splits")
        print("saved", cost[0] - cost[1], 1 - cost[1] / cost[0])
    joint = total([r for r in graph if r["mode"] == "all"], "ops")
    print("joint + down", joint + cost[1])
    s = table("results/scales.csv")
    before = total(s, "before")
    after = total(s, "after")
    for r in s:
        print(
            r["projection"],
            int(r["before"]) - int(r["after"]),
            1 - int(r["after"]) / int(r["before"]),
        )
    print("weight scales", before, after, 1 - after / before)
    print(
        "scale products including activations",
        before * 5,
        after + 22528,
        1 - (after + 22528) / (before * 5),
    )
    print(
        "max relative fp32 difference",
        max(float(r["fold_stock"]) for r in table("results/errors.csv")),
    )


if __name__ == "__main__":
    show()

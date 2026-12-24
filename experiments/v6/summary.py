"""Recompute headline counts from CSV files, without any compiled dependencies."""

import csv
from pathlib import Path


def records(path, **where):
    with open(path) as f:
        return [
            r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())
        ]


def total(rows, col):
    return sum(int(r[col]) for r in rows)


def show(label, old, new):
    print(
        f"{label}: {old:,} -> {new:,}; saved {old - new:,} ({100 * (1 - new / old):.4f}%)"
    )


if __name__ == "__main__":
    oldpair = records("v5/check.csv", mode="all")
    olddown = records("v5/pruned.csv", width="mixed")
    full = records("out/check.csv", mode="edges", kind="pair") + records(
        "out/pluscheck.csv", mode="edges"
    )
    limited = records("out/check.csv", mode="control", kind="pair") + records(
        "out/pluscheck.csv", mode="control"
    )
    search = records("out/search.csv", kind="pair") + records("out/plus.csv")
    assert len(search) == len(full) == len(limited) == 176
    for a, b, c in zip(full, limited, search):
        assert a["group"] == b["group"] == c["group"]
        assert a["depth"] == b["depth"] == "7" and a["base"] == b["base"]
        assert int(a["base"]) - int(a["ops"]) == int(c["selected"])
        assert int(b["base"]) - int(b["ops"]) == int(c["control"])
        assert (
            a["neutralized"] == c["neutralized_coordinates"] and b["neutralized"] == "0"
        )
    before = total(oldpair + olddown, "ops")
    after = total(full, "ops")
    show("gate+up", total(oldpair, "ops"), total(full[:40], "ops"))
    show("down", total(olddown, "ops"), total(full[40:], "ops"))
    show("v5 -> v6", before, after)
    show("rebuilt dictionary + direct pairs", before, total(full, "base"))
    show("triples, no cancellation", total(full, "base"), total(limited, "ops"))
    show("allow cancellation", total(limited, "ops"), after)
    print(
        "improved groups vs v5",
        sum(int(x["ops"]) < int(y["ops"]) for x, y in zip(full, oldpair + olddown)),
    )
    print(
        "triples",
        total(search, "selected"),
        "with cancellation",
        total(search, "cancelling_used"),
        "neutralized coordinates",
        total(full, "neutralized"),
    )
    assert total(records("out/distance.csv"), "adjacent_equal_keys") == 0
    if Path("out/holdout.csv").exists():
        for block in ["31", "63"]:
            test = records("out/holdout.csv", block=block)
            if len(test) != 176:
                print("partial block", block, len(test))
                continue
            assert all(int(x["depth"]) == 7 for x in test)
            show(
                "greedy pairs -> v6, block " + block,
                total(test, "base"),
                total(test, "v6"),
            )
            print("improved groups", sum(int(x["base"]) > int(x["v6"]) for x in test))

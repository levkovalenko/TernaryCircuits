"""One exact round of shared pairs over fixed signed eight-coordinate forms."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from prepare import group, tensors


def codes(w):
    # Signed balanced ternary uniquely represents an ordered 8-tuple.
    return w.reshape(len(w), 16, 8).astype("i2") @ (3 ** np.arange(8, dtype="i2"))


def repeated(c, aligned):
    # A key identifies the two positions and the two forms up to joint sign.
    for i, j in combinations(range(16), 2):
        if aligned and i // 4 != j // 4:
            continue
        a, b = c[:, i].astype("i4"), c[:, j].astype("i4")
        key = np.where((a != 0) & (b != 0), np.abs(a * 6561 + b), 0)
        order = key.argsort(kind="stable")
        s = key[order]
        hits = np.flatnonzero((s[:-1] == s[1:]) & (s[:-1] != 0))
        k = 0
        while k < len(hits):
            start = end = hits[k]
            k += 1
            while k < len(hits) and hits[k] == end + 1:
                end += 1
                k += 1
            yield i, j, tuple(map(int, order[start : end + 2]))


def candidates(c, aligned):
    # Subsets are required: a partial use of a frequent pair can free other matches.
    items = []
    for i, j, rows in repeated(c, aligned):
        if len(rows) > 10:
            raise ValueError("This solver targets rare collisions")
        for size in range(2, len(rows) + 1):
            items.extend((i, j, rr) for rr in combinations(rows, size))
    return items


def optimal(items):
    # Build sparse conflicts via positions, solve each component independently.
    bycell = defaultdict(list)
    for k, (i, j, rows) in enumerate(items):
        for r in rows:
            bycell[16 * r + i].append(k)
            bycell[16 * r + j].append(k)
    adj = [set() for _ in items]
    for ids in bycell.values():
        for k in ids:
            adj[k].update(ids)
    selected = []
    largest = 0
    visited = set()
    for k in range(len(items)):
        if k in visited:
            continue
        comp = {k}
        queue = [k]
        while queue:
            v = queue.pop()
            for u in adj[v] - comp:
                comp.add(u)
                queue.append(u)
        visited.update(comp)
        largest = max(largest, len(comp))
        if len(comp) == 1:
            selected.append(items[k])
            continue
        sub = sorted(comp)
        masks = [sum(1 << p for p, u in enumerate(sub) if u in adj[v]) for v in sub]

        @lru_cache(None)
        def best(mask):
            if mask == 0:
                return (0, ())
            idx = (mask & -mask).bit_length() - 1
            skip = best(mask ^ (1 << idx))
            value, taken = best(mask & ~masks[idx])
            take = (value + len(items[sub[idx]][2]) - 1, taken + (idx,))
            return max(take, skip)

        selected.extend(items[sub[idx]] for idx in best((1 << len(sub)) - 1)[1])
    return selected, largest


def save(path, selected):
    # One row per occurrence. IDs and row numbers < 65536.
    ids = [(k, i, j, r) for k, (i, j, rows) in enumerate(selected) for r in rows]
    if len(selected) >= 65536:
        raise ValueError("id overflow")
    np.save(path, np.array(ids, dtype="<u2").reshape(-1, 4))


def search(g):
    c = codes(group(t, g))
    options = candidates(c, False)
    res = []
    for mode in ("all", "q32"):
        items = [p for p in options if mode == "all" or p[0] // 4 == p[1] // 4]
        selected, largest = optimal(items)
        save(f"plans/{mode}-{g:02d}.npy", selected)
        res.append(
            (
                g,
                mode,
                len(items),
                largest,
                len(selected),
                sum(len(rr) - 1 for _, _, rr in selected),
            )
        )
    return res


if __name__ == "__main__":
    import csv
    import multiprocessing
    import sys

    t = tensors()
    Path("plans").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    with (
        multiprocessing.get_context("fork").Pool(
            int(sys.argv[1]) if len(sys.argv) > 1 else 3
        ) as p,
        open("results/search.csv", "w") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            ["group", "mode", "candidates", "max_component", "shared_nodes", "saving"]
        )
        for info in p.imap(search, range(40)):
            writer.writerows(info)
            f.flush()

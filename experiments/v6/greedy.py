"""Common baseline for the two transfer tests. Allow high-multiplicity motifs."""

import numpy as np

from discover import chunks
from v5.solve import repeated


def greedy(w, p):
    x = chunks(w, p)
    c = x.astype("i2") @ (3 ** np.arange(8, dtype="i2"))
    cap = np.array([0, 1, 2, 4, 4, 8, 8, 8, 8])[np.count_nonzero(x, axis=2)]
    room = 128 - cap.sum(1)
    occupied = np.zeros_like(cap, dtype=bool)
    pre = []
    for i, j, rr in sorted(repeated(c, False), key=lambda v: -len(v[2])):
        rows = [
            r
            for r in rr
            if not occupied[r, i]
            and not occupied[r, j]
            and room[r] >= abs(cap[r, i] - cap[r, j])
        ]
        if len(rows) < 2:
            continue
        z = len(pre)
        for r in rows:
            room[r] -= abs(cap[r, i] - cap[r, j])
            occupied[r, i] = occupied[r, j] = True
            pre.append((z, i, j, r))
    return np.array(pre, dtype="i4").reshape(-1, 4)

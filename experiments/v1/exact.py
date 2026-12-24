"""Small-instance exact addition/subtraction synthesis with free signs."""

import json
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from bonsai import decode, load
from tree import Graph, baseline, build, optimize


def solve(w, max_states=500_000):
    """Prove optimality by exhaustive deepening, raising on budget exhaustion.

    Search is over integer linear forms. Intermediate magnitudes need not be
    ternary. Available targets can always be moved to the front of a solution.
    """
    _, n = w.shape
    cost, split = optimize(w)
    upper = int(cost[0, n])
    # Each coefficient is bounded by 2**upper; signed radix encoding is injective.
    basis = tuple(1 << (i * (upper + 2)) for i in range(n))
    targets = tuple(sum(int(x) * b for x, b in zip(row, basis)) for row in w)
    needed = frozenset(map(abs, targets)).difference(basis, (0,))
    lower = max(len(needed), int(np.count_nonzero(w, axis=1).max()) - 1)
    count = 0
    history = []

    def search(forms, remain, budget, chain, seen):
        nonlocal count
        if not remain:
            return chain, forms
        key = frozenset(forms)
        if key in seen:
            return None
        seen.add(key)
        count += 1
        if count > max_states:
            raise TimeoutError("Unproven: state budget exhausted")
        next_ops = {}
        for i, j in combinations_with_replacement(range(len(forms)), 2):
            for s in (1, -1):
                value = forms[i] + s * forms[j]
                magnitude = abs(value)
                if not magnitude or magnitude in key:
                    continue
                sign = 1 if value > 0 else -1
                op = (sign * (i + 1), sign * s * (j + 1))
                if magnitude in remain:
                    return search(
                        forms + (magnitude,),
                        remain - {magnitude},
                        budget - 1,
                        chain + [op],
                        seen,
                    )
                if budget > len(remain):
                    next_ops[magnitude] = op
        if budget == len(remain) + 1:
            # At least one missing target must become immediately reachable
            # from the single remaining auxiliary and an available operand.
            possible = {
                abs(target + s * old)
                for target in remain
                for old in forms
                for s in (1, -1)
            }
            possible.update(t // 2 for t in remain if t % 2 == 0)
            next_ops = {v: op for v, op in next_ops.items() if v in possible}
        for magnitude, op in next_ops.items():
            solution = search(
                forms + (magnitude,), remain, budget - 1, chain + [op], seen
            )
            if solution is not None:
                return solution
        return None

    for budget in range(lower, upper):
        before = count
        result = search(basis, needed, budget, [], set())
        history.append([budget, count - before, result is not None])
        if result is not None:
            chain, forms = result
            refs = {f: i + 1 for i, f in enumerate(forms)}
            outs = [refs[abs(t)] * (1 if t > 0 else -1) if t else 0 for t in targets]
            graph = Graph(
                n, [np.array([op], dtype=np.int32) for op in chain], np.array(outs)
            )
            np.testing.assert_array_equal(graph.evaluate(np.eye(n, dtype=np.int64)), w)
            return graph, history
    graph = build(w, split)
    np.testing.assert_array_equal(graph.evaluate(np.eye(n, dtype=np.int64)), w)
    history.append([upper, 0, True])
    return graph, history


def solve_transposed(w):
    """Prune zero rows/columns, solve the transpose and reverse the edges."""
    m, n = w.shape
    rows = np.flatnonzero(w.any(1))
    cols = np.flatnonzero(w.any(0))
    outputs = np.zeros(m, dtype=int)
    if not len(rows):
        return Graph(n, [], outputs), []
    dual, history = solve(w[np.ix_(rows, cols)].T)
    pending = [[] for _ in range(dual.n + dual.size + 1)]
    layers = []

    def send(ref, value):
        pending[abs(ref)].append(value if ref > 0 else -value)

    def collect(i):
        terms = pending[i]
        total = terms[0]
        for other in terms[1:]:
            layers.append(np.array([[total, other]], dtype=int))
            total = n + len(layers)
        return total

    for j, ref in zip(cols, dual.outputs):
        send(ref, int(j) + 1)
    ops = [op for layer in dual.layers for op in layer]
    for i, (a, b) in reversed(list(enumerate(ops, dual.n + 1))):
        total = collect(i)
        send(a, total)
        send(b, total)
    for i, row in enumerate(rows, 1):
        outputs[row] = collect(i)
    graph = Graph(n, layers, outputs)
    if graph.size != dual.size + len(cols) - len(rows):
        raise ArithmeticError("Transposition cost mismatch")
    np.testing.assert_array_equal(graph.evaluate(np.eye(n, dtype=np.int64)), w)
    return graph, history


def small_cases():
    records = []
    rng = np.random.default_rng(42)
    blocks = load()
    for i in range(100):
        g = i % 40
        row = int(rng.integers(0, 17408 - 4 + 1))
        col = int(rng.integers(0, 128 - 5 + 1))
        w, _ = decode(blocks[row : row + 4, g])
        w = w[:, col : col + 5]
        print(i, flush=True)
        exact, history = solve_transposed(w)
        records.append(
            {
                "row": row,
                "group": g,
                "col": col,
                "weights": w.tolist(),
                "independent": baseline(w),
                "balanced": build(w).size,
                "ordered": int(optimize(w)[0][0, -1]),
                "minimum": exact.size,
                "transpose_search": history,
                "ops": [op.tolist() for layer in exact.layers for op in layer],
                "outputs": exact.outputs.tolist(),
            }
        )
    return records


if __name__ == "__main__":
    cases = small_cases()
    Path("results").mkdir(exist_ok=True)
    Path("results/exact.json").write_text(json.dumps(cases, indent=2))
    print(
        {
            k: sum(c[k] for c in cases)
            for k in ("independent", "balanced", "ordered", "minimum")
        }
    )
    print("Optimal trees:", sum(c["ordered"] == c["minimum"] for c in cases))

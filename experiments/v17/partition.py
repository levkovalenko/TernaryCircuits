"""Static count for a more flexible set of exact table programs. No latency claim."""
import csv
from functools import lru_cache
from graphs import cost, OUT


@lru_cache(None)
def optimize(rows, remaining=32):
    # Costs one term per segment, then subtract the first term for each row.
    if not remaining:
        return 0, ()
    candidates = []
    for width in range(1, min(remaining, 10)+1):
        dictionary = (3**width-1)//2-width
        subtotal, other = optimize(rows, remaining-width)
        candidates.append((dictionary+rows+subtotal, tuple(sorted((width,*other)))))
    return min(candidates)


def main():
    with (OUT/"matrices.csv").open() as f:
        rows = list(csv.DictReader(f))
    implemented = optimized = 0
    for m in sorted(set(int(r["rows"]) for r in rows)):
        minimum, widths = optimize(m)
        subset = [r for r in rows if int(r["rows"]) == m]
        actual = sum(cost(r)[1]["circuit"]+cost(r)[1]["combine"] for r in subset)
        possible = sum(int(r["groups"])*(4*(minimum-m)+3*m) for r in subset)
        assert possible <= actual
        implemented += actual
        optimized += possible
        print(f"rows={m} tensors={len(subset)} split={'+'.join(map(str,widths))} "
              f"measured_program_ops={actual} predicted_program_ops={possible}")
    print(f"implemented={implemented} predicted={optimized} available={implemented-optimized}")


if __name__ == "__main__":
    main()

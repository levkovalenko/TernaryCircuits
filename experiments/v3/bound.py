"""Minimum within the fixed-width-independent complete dictionary family only."""
from functools import lru_cache


def solve(rows, width=128):
    # All segment outputs, including zero, are consumed by a fixed reduction.
    # Price the root reduction as one add per segment, then subtract one per row.
    @lru_cache(maxsize=None)
    def cost(n):
        if not n:
            return 0, ()
        choices = []
        for k in range(1,n+1):
            subtotal,parts=cost(n-k)
            choices.append((subtotal+rows+(3**k-1)//2-k,parts+(k,)))
        return min(choices)
    total,parts=cost(width)
    return total-rows, parts


if __name__=="__main__":
    for rows in (17408,34816):
        value,parts=solve(rows)
        print(rows,'rows, widths',parts,'per group',value,'total',40*value)

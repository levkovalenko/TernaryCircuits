"""Minimum depth assembly from a complete alphabet of chunk forms."""

from functools import lru_cache


def optimal_widths(rows=5120, n=128):
    @lru_cache(None)
    def dp(i):
        if not i:
            return 0, ()
        return min(
            (dp(i - k)[0] + rows + (3**k - 1) // 2 - k, (k,) + dp(i - k)[1])
            for k in range(1, i + 1)
        )

    value, p = dp(n)
    return value - rows, p

"""Fixed family of one-sided tests under independent uniform draws."""
from functools import lru_cache
from math import comb, exp, fsum, lgamma, log, log1p

import numpy as np


def hypergeom(size, selected, drawn):
    if not 0 <= selected <= size or not 1 <= drawn <= size:
        raise ValueError("Invalid urn geometry")
    return [comb(selected, k) * comb(size - selected, drawn - k) / comb(size, drawn)
            for k in range(min(selected, drawn) + 1)]


def binomial_tail(n, p, k):
    """Pr[X >= k] with no subtraction of nearly equal probabilities."""
    if not 0 <= p <= 1 or n < 0:
        raise ValueError("Invalid binomial law")
    if k <= 0 or p == 1 and k <= n:
        return 1.
    if k > n or p == 0:
        return 0.
    const = lgamma(n + 1)
    lp, lq = log(p), log1p(-p)
    return min(1., fsum(exp(const - lgamma(i+1) - lgamma(n-i+1) + i*lp + (n-i)*lq)
                        for i in range(k, n+1)))


@lru_cache(maxsize=12)
def total_tail(n, size, selected, drawn):
    """Survival probabilities for the sum of n uniform intersections."""
    if n < 1:
        raise ValueError("Missing draws")
    result = np.ones(1)
    power = np.asarray(hypergeom(size, selected, drawn))
    while n:
        if n & 1:
            result = np.convolve(result, power)
        n //= 2
        if n:
            power = np.convolve(power, power)
    result /= result.sum()
    return tuple(np.minimum(1., np.cumsum(result[::-1])[::-1]).tolist())


def holm(pvalues):
    """Adjust a family of unique tests. No independence between tests is assumed."""
    running, out = 0., {}
    if not all(0 <= p <= 1 for p in pvalues.values()):
        raise ValueError("Invalid p-value")
    for i, key in enumerate(sorted(pvalues, key=pvalues.get)):
        running = max(running, pvalues[key] * (len(pvalues) - i))
        out[key] = min(running, 1.)
    return out


def may_advance(top, paid, observed, reference, coverage, incumbent):
    """Evidence must apply to the same ranking, game and budget."""
    return (top["holm"] <= .05 and paid["holm"] <= .05 and top["positive"] >= 3
            and observed[1] > reference[1] and observed[0] >= reference[0]
            and coverage[0] >= incumbent[0] and coverage[1] >= incumbent[1])

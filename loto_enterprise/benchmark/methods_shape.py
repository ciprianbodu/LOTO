"""Next-day inclusion rates conditioned on the preceding day's geometric profile."""

from __future__ import annotations

from functools import lru_cache
from math import comb

import numpy as np

from .methods_compact import _daily_rates, _marginal, _scores

_PRIOR_DAYS = 32


def _edge_count_variance(n: int, k: int, step: int) -> float:
    """Variance of the number of selected label pairs of difference 'step'."""
    edges = max(0, n - step)
    # Pairs of edges share a vertex in precisely the chains (a, a+d, a+2d).
    touching = max(0, n - 2 * step)
    separate = comb(edges, 2) - touching

    def inclusion(order: int) -> float:
        return comb(k, order) / comb(n, order) if n >= order else 0.0

    mean = edges * inclusion(2)
    return mean + 2 * (touching * inclusion(3) + separate * inclusion(4)) - mean**2


@lru_cache(maxsize=32)
def _uniform_scales(n: int, k: int) -> np.ndarray:
    """Exact standard deviations of the six features under uniform sampling."""
    third = n // 3
    # Finite-population variance of the count selected in a fixed group.
    def group_variance(size: int) -> float:
        proportion = size / n
        return k * proportion * (1 - proportion) * (n - k) / (n - 1) if n > 1 else 0.0

    span_var = 0.0
    if k > 1:
        spans = np.arange(k - 1, n)
        counts = [(n - int(r)) * comb(int(r) - 1, k - 2) for r in spans]
        probabilities = np.array(counts, dtype=float) / comb(n, k)
        span_mean = np.dot(spans, probabilities)
        span_var = np.dot((spans - span_mean) ** 2, probabilities)

    variances = [group_variance(third), group_variance(third), group_variance(n // 2),
                 span_var, _edge_count_variance(n, k, 1), _edge_count_variance(n, k, 7)]
    return np.sqrt(np.maximum(variances, 0.0))


def _draw_profiles(draws: np.ndarray, n: int) -> np.ndarray:
    """Low/high outer thirds, evens, span, adjacent labels and vertical grid edges."""
    balls = np.sort(draws, axis=1)
    left, right = np.triu_indices(balls.shape[1], k=1)
    gaps = balls[:, right] - balls[:, left]
    return np.column_stack((
        (balls <= n // 3).sum(axis=1),
        (balls > n - n // 3).sum(axis=1),
        (balls % 2 == 0).sum(axis=1),
        balls[:, -1] - balls[:, 0],
        (gaps == 1).sum(axis=1),
        (gaps == 7).sum(axis=1),
    ))


def score_shape_transition_shrink(
    draws_2d: np.ndarray, max_num: int, *, history_cutoffs=None,
) -> dict[int, float]:
    """Estimate P(ball in next draw) by smoothing known day-to-day transitions.

    The reference population is the same trailing window of up to 384 complete
    days as the compact scorers. Both profile and response are averages of
    actual draws within each date. For each historical transition A -> B, use
    exp(-0.5 * squared standardized distance(A, latest profile)) for B's rate.
    The fixed bandwidth uses fair-draw standard deviations, omitting constant
    features. Add 32 pseudo-days at the smoothed marginal rate. A mixture of
    daily inclusion vectors remains in [0, 1] and sums to the balls drawn.
    """
    rates, fair = _daily_rates(draws_2d, max_num, history_cutoffs)
    prior = _marginal(rates, fair)
    if len(rates) < 2 or fair == 1.0:
        return _scores(prior)

    draws = np.asarray(draws_2d)
    if history_cutoffs is None:
        profiles = _draw_profiles(draws[-len(rates):], max_num)
    else:
        cutoffs = np.asarray(history_cutoffs)
        starts = np.flatnonzero(cutoffs == np.arange(len(draws)))[-len(rates):]
        profiles_by_draw = _draw_profiles(draws[starts[0]:], max_num)
        sizes = np.diff(np.append(starts, len(draws)))
        profiles = np.add.reduceat(profiles_by_draw, starts - starts[0], axis=0) / sizes[:, None]

    scales = _uniform_scales(int(max_num), draws.shape[1])
    active = scales > 1e-10
    differences = (profiles[:-1, active] - profiles[-1, active]) / scales[active]
    weights = np.exp(-0.5 * np.einsum("ij,ij->i", differences, differences))
    posterior = (weights @ rates[1:] + _PRIOR_DAYS * prior) / (weights.sum() + _PRIOR_DAYS)
    return _scores(posterior)


score_shape_transition_shrink._uses_history_cutoffs = True

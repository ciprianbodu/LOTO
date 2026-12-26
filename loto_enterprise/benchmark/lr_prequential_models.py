"""Prefix-only experiments on unordered fixed-size draws from one urn.

Both models learn from the first complete date. The requested start only
slices the output. Priors, feature definitions and step sizes are fixed
before replay. The returned orders make no claim of improved lottery odds.
"""

from math import comb
from operator import index

import numpy as np

from loto_enterprise.benchmark.methods_compact import _daily_rates
from loto_enterprise.benchmark.pattern_probabilities import set_distribution
from loto_enterprise.core.ranking import rank_by_score


# Symmetric log odds for the alternatives. No fitting of the effect grid.
_EFFECTS = np.array([-0.20, -0.06, 0.06, 0.20])


def _past_groups(rates, size):
    """Binary exposures available before each day, plus elapsed draw days."""
    days, maximum = rates.shape
    t = np.arange(days + 1)[:, None]
    seen = np.where(rates > 0, t[1:], 0)
    last = np.maximum.accumulate(np.vstack((np.zeros((1, maximum), int), seen)), axis=0)
    # Zero means no prior appearance, so an unseen ball has no measured gap.
    gap = np.where(last > 0, t + 1 - last, 0)
    prefix = np.vstack((np.zeros(maximum), np.cumsum(rates, axis=0)))
    groups = np.stack((
        gap == 1,
        (gap >= 2) & (gap <= 4),
        gap * size >= 2 * maximum,
        prefix * maximum > t * size,
    ), axis=1)
    return groups, gap


def _tilts(maximum, size):
    """Exact normalizers relative to uniform, and marginal inclusion contrasts.

    For a group of m balls the null count J is hypergeometric. An alternative
    multiplies the probability of each set by exp(effect * J) / Z.
    """
    j = np.arange(size + 1)
    null = np.array([
        [comb(m, r) * comb(maximum - m, size - r) for r in range(size + 1)]
        for m in range(maximum + 1)
    ], dtype=float) / comb(maximum, size)
    tilt = np.exp(j[:, None] * _EFFECTS)
    z = null @ tilt
    mean = (null * j) @ tilt / z
    m = np.arange(1, maximum)[:, None]
    contrast = np.zeros_like(mean)
    contrast[1:-1] = mean[1:-1] / m - (size - mean[1:-1]) / (maximum - m)
    log_z = np.log(z)
    log_z[0], log_z[-1] = 0.0, size * _EFFECTS
    return log_z, contrast


def _bayesian(groups, rates, multiplicity, size):
    """Bayesian model average with half the original mass on uniform.

    Each alternative has one persistent group rule and signed effect. All
    draws in a day share a forecast. Given the model they are independent,
    so the log evidence adds only after all draws of that day are complete.
    """
    maximum = rates.shape[1]
    fair = size / maximum
    log_z, contrast = _tilts(maximum, size)
    counts = groups.sum(axis=2)
    observed = np.einsum("dgn,dn->dg", groups[:-1], rates)
    increments = multiplicity[:, None, None] * (
        observed[:, :, None] * _EFFECTS - log_z[counts[:-1]]
    )
    scores = np.zeros((*counts.shape, len(_EFFECTS)))
    np.cumsum(increments, axis=0, out=scores[1:])
    # Relative prior odds sum to one. Uniform has log odds zero.
    scores -= np.log(groups.shape[1] * len(_EFFECTS))
    offset = np.maximum(0.0, scores.max(axis=(1, 2), keepdims=True))
    weights = np.exp(scores - offset)
    weights /= np.exp(-offset) + weights.sum(axis=(1, 2), keepdims=True)
    # Centering the contrasts restores k total units of probability.
    slopes = (weights * contrast[counts]).sum(axis=2)
    centered = groups - counts[:, :, None] / maximum
    return fair + np.einsum("dg,dgn->dn", slopes, centered)


def _online(rates, gap, size):
    """Regularized online log-linear model on sets with exactly k balls.

    The gradient uses the exact predictive marginals. Each update takes one
    Newton-like step with cumulative curvature evaluated at uniform, starting
    from a zero-centered L2 prior of precision 100. For centered features the
    uniform Fisher matrix is p(1-p) N/(N-1) X.T @ X. Each date has unit
    training weight, including dates with several draws.
    """
    days, maximum = rates.shape
    fair = size / maximum
    fisher = fair * (1 - fair) * maximum / (maximum - 1)
    decay = 0.5 ** (1 / 104)
    previous = np.zeros(maximum)
    earlier = np.zeros(maximum)
    transition = np.zeros((maximum, maximum))
    beta = np.zeros(5)
    precision = 100.0 * np.eye(len(beta))
    predictions = np.empty((days + 1, maximum))
    for day in range(days + 1):
        # Residual associations are directional. A -> B uses adjacent
        # complete dates, so no ball of the predicted day enters its features.
        dependence = np.tanh(previous @ transition / size)
        wait = gap[day] * fair
        x = np.column_stack((
            previous, earlier, previous * earlier,
            np.where(wait > 0, np.exp(-wait) - 0.5, 0.0), dependence,
        ))
        x -= x.mean(axis=0)
        probs, _ = set_distribution(np.exp((x @ beta)[None, :]), size)
        predictions[day] = probs[0]
        if day == days:
            break
        precision += fisher * (x.T @ x)
        beta += np.linalg.solve(precision, x.T @ (rates[day] - probs[0]))
        # Keep odds finite even for synthetic, perfectly separable series.
        beta /= max(1.0, np.linalg.norm(beta) / 2.0)
        current = rates[day] - fair
        transition *= decay
        transition += np.outer(previous, current)
        earlier, previous = previous, current
    return predictions


def predictive_rankings(matrix, maximum, bounds, start):
    """One full ordering per draw from the start date, then the next forecast."""
    data, cutoffs = np.asarray(matrix), np.asarray(bounds)
    if isinstance(start, (bool, np.bool_)):
        raise ValueError("Invalid daily start")
    start = index(start)
    rates, _ = _daily_rates(data, maximum, cutoffs, all_days=True)
    if (data.ndim != 2 or data.dtype.kind not in "iu" or not 1 <= data.shape[1] < maximum
            or not 0 <= start <= len(data) or (start < len(data) and cutoffs[start] != start)):
        raise ValueError("Expected complete days and a valid main urn")
    size = data.shape[1]
    starts = np.append(np.flatnonzero(cutoffs == np.arange(len(data))), len(data))
    multiplicity = np.diff(starts)
    groups, gap = _past_groups(rates, size)
    probabilities = {
        "bayesian": _bayesian(groups, rates, multiplicity, size),
        "online": _online(rates, gap, size),
    }
    result = {}
    for method, daily in probabilities.items():
        rows = []
        for day in range(int(np.searchsorted(starts, start)), len(starts)):
            scores = dict(enumerate(daily[day].round(12).tolist(), 1))
            order = rank_by_score(scores, int(maximum))
            repeats = int(multiplicity[day]) if day < len(multiplicity) else 1
            rows.extend(order.copy() for _ in range(repeats))
        result[method] = rows
    return result

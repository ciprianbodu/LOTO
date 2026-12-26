"""Two deterministic formula searches for chronological main-urn rankings.

Each training observation is a ball's inclusion rate over a complete date.
The predictors for that date use only earlier dates. The equations are fit on
at most 192 prior dates at fixed 32-day boundaries (every eight days in the
first month). Daily predictions between fits still use fresh features. The
scores order balls, they are not calibrated probabilities of a prize.
"""

from itertools import combinations_with_replacement
from operator import index
from random import Random

import numpy as np

from loto_enterprise.benchmark.methods_compact import _daily_rates
from loto_enterprise.core.ranking import rank_by_score


_WINDOW = 192
_PERIOD = 32
_POPULATION = 32
_GENERATIONS = 5
_SEED = 24122026
_BINARY = {
    "+": np.add,
    "-": np.subtract,
    "*": np.multiply,
    "/": lambda a, b: a / (1 + np.abs(b)),
    "max": np.maximum,
}


def _features(rates, fair):
    """Eight bounded features, indexed by the day being forecast (including next)."""
    days, maximum = rates.shape
    last = np.vstack((np.zeros((1, maximum)), rates - fair))
    penultimate = np.vstack((last[:1], last[:-1]))
    features = [last, penultimate]
    totals = np.cumsum(last, axis=0)
    t = np.arange(days + 1)
    for window in (8, 32, 128, 384):
        left = np.maximum(0, t - window)
        scale = np.sqrt(1 + (t - left) * fair * (1 - fair))
        features.append((totals - totals[left]) / scale[:, None])

    seen = np.maximum.accumulate(np.where(rates > 0, t[1:, None], 0), axis=0)
    seen = np.vstack((np.zeros((1, maximum), dtype=seen.dtype), seen))
    gap = np.log1p(t[:, None] - seen)
    features.append(gap - gap.mean(axis=1, keepdims=True))
    adjacent = np.zeros_like(last)
    adjacent[:, 1:] += last[:, :-1]
    adjacent[:, :-1] += last[:, 1:]
    adjacent[:, 1:-1] *= 0.5
    features.append(adjacent)
    return np.clip(np.stack(features), -3, 3)


def _evaluate(tree, x):
    """A leaf is a feature index. Functions are restricted to the local grammar."""
    if isinstance(tree, int):
        return x[tree]
    op, a, b = tree
    return _BINARY[op](_evaluate(a, x), _evaluate(b, x))


def _symbolic(x, target, forecast):
    """Greedy sparse symbolic regression with joint ridge refits of up to four terms.

    Enumerate each feature, each product (squares included) and each protected
    self-ratio x/(1+abs(x)). Choose the next normalized term by residual
    correlation. The penalty equals 5% of each standardized column's energy.
    """
    leaves = range(len(x))
    terms = [*leaves, *(("*", i, j) for i, j in combinations_with_replacement(leaves, 2)),
             *(("/", i, i) for i in leaves)]
    atoms = np.stack([_evaluate(term, x) for term in terms])
    atoms -= atoms.mean(axis=2, keepdims=True)
    norms = np.sqrt(np.einsum("ijk,ijk->i", atoms, atoms)).clip(min=1e-10)
    atoms /= norms[:, None, None]
    chosen = []
    residual = target
    scores = np.zeros(forecast.shape[1:])
    for _ in range(4):
        gain = np.abs(np.einsum("ijk,jk->i", atoms, residual))
        gain[chosen] = 0
        best = int(gain.argmax())
        if gain[best] < 1e-10:
            break
        chosen.append(best)
        basis = atoms[chosen]
        gram = np.einsum("ijk,ljk->il", basis, basis)
        response = np.einsum("ijk,jk->i", basis, target)
        coef = np.linalg.solve(gram + 0.05 * np.eye(len(chosen)), response)
        residual = target - np.einsum("i,ijk->jk", coef, basis)
    # Centering subtracts a day-specific constant and cannot change ranks.
    if chosen:
        for i, weight in zip(chosen, coef, strict=True):
            scores += weight / norms[i] * _evaluate(terms[i], forecast)
    return scores


def _paths(tree):
    yield ()
    if isinstance(tree, tuple):
        for i in (1, 2):
            for path in _paths(tree[i]):
                yield (i, *path)


def _graft(tree, path, branch):
    if not path:
        return branch
    child, *rest = path
    updated = list(tree)
    updated[child] = _graft(tree[child], rest, branch)
    return tuple(updated)


def _genetic(x, target, anchor, forecast):
    """Five populations of 32 bounded trees. Fitness is daily-centered cosine
    similarity to observed inclusion rates minus 0.0005 per internal node.
    Keep four elites. Tournaments of three select parents for subtree crossover,
    followed by subtree mutation with probability 0.30. Depth is at most four.
    Average the four best distinct trees after daily standardization. This
    keeps a binary rule (e.g. repeat vs. non-repeat) from deciding every tie
    by ball number and prevents high-magnitude products dominating the score.
    """
    rng = Random(_SEED + anchor * 100 + x.shape[-1])
    operators = tuple(_BINARY)

    def grow(depth):
        if not depth or rng.random() < 0.25:
            return rng.randrange(len(x))
        return (rng.choice(operators), grow(depth - 1), grow(depth - 1))

    cache = {}
    magnitude = np.sqrt(np.einsum("ij,ij->", target, target))

    def fitness(tree):
        if tree not in cache:
            values = _evaluate(tree, x)
            centered = values - values.mean(axis=1, keepdims=True)
            norm = np.sqrt(np.einsum("ij,ij->", centered, centered))
            fit = np.einsum("ij,ij->", centered, target) / max(magnitude * norm, 1e-10)
            cache[tree] = fit - 0.0005 * (len(list(_paths(tree))) // 2)
        return cache[tree]

    population = list(range(len(x))) + [grow(2) for _ in range(_POPULATION - len(x))]
    for _ in range(_GENERATIONS - 1):
        ordered = sorted(population, key=fitness, reverse=True)
        children = ordered[:4]
        while len(children) < _POPULATION:
            left = max(rng.sample(ordered, 3), key=fitness)
            right = max(rng.sample(ordered, 3), key=fitness)
            branch = right
            for i in rng.choice(list(_paths(right))):
                branch = branch[i]
            child = _graft(left, rng.choice(list(_paths(left))), branch)
            if rng.random() < 0.30:
                child = _graft(child, rng.choice(list(_paths(child))), grow(2))
            if any(len(path) > 4 for path in _paths(child)):
                child = left
            children.append(child)
        population = children
    for tree in population:
        fitness(tree)
    elite = sorted(cache, key=cache.get, reverse=True)[:4]
    scores = np.zeros(forecast.shape[1:])
    for tree in elite:
        values = _evaluate(tree, forecast)
        scores += (values - values.mean(axis=1, keepdims=True)) / values.std(axis=1, keepdims=True).clip(min=1e-10)
    return scores / len(elite)


def symbolic_rankings(matrix, maximum, bounds, start):
    """Return one permutation for each draw from start and one for the next day."""
    draws, cutoffs = np.asarray(matrix), np.asarray(bounds)
    if (draws.ndim != 2 or draws.dtype.kind not in "iu" or not 2 <= draws.shape[1] < maximum
            or isinstance(start, (bool, np.bool_))):
        raise ValueError("Invalid main-urn history")
    start = index(start)
    rates, fair = _daily_rates(draws, maximum, cutoffs, all_days=True)
    if not 0 < start <= len(draws) or (start < len(draws) and cutoffs[start] != start):
        raise ValueError("Expected a complete day with prior history")

    starts = np.append(np.flatnonzero(cutoffs == np.arange(len(draws))), len(draws))
    repeats = np.diff(np.append(starts, len(draws) + 1))
    first = int(np.searchsorted(starts, start))
    features = _features(rates, fair)
    orders = {"symbolic_regression": [], "genetic_programming": []}
    while first < len(starts):
        # Anchor to the beginning of history, not to the requested replay span.
        step = 1 if first < 8 else 8 if first < _PERIOD else _PERIOD
        anchor = first - first % step
        end = min(anchor + step, len(starts))
        training = slice(max(1, anchor - _WINDOW), anchor)
        x = features[:, training]
        y = rates[training] - fair
        future = features[:, first:end]
        if len(y):
            regression = _symbolic(x, y, future)
            genetic = _genetic(x, y, anchor, future)
        else:
            regression = genetic = future[0]
        for name, scores in zip(orders, (regression, genetic), strict=True):
            for day, vector in enumerate(scores, first):
                ranking = rank_by_score(dict(enumerate(vector.round(12).tolist(), 1)), maximum)
                orders[name].extend(ranking.copy() for _ in range(repeats[day]))
        first = end
    return orders

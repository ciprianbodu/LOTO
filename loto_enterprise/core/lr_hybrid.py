"""Hybrid main-urn rankings. Selection on paid 4+ and 5+ remains external."""

from functools import lru_cache
from numbers import Integral

import numpy as np

from loto_enterprise.benchmark.lr_prequential_models import predictive_rankings
from loto_enterprise.core.ranking import rank_by_score


HYBRID_NAMES = {
    "online": "Învățare online",
    "online_patterns": "Învățare online și model probabilistic",
    "online_pairs": "Învățare online și perechi pe 55% din istoric",
    "online_multiscale": "Învățare online și frecvențe pe mai multe intervale",
    "online_consensus": "Învățare online și consensul celor patru clasamente",
    "online_bayes": "Învățare online și medie bayesiană",
    "online_adaptive": "Ponderi adaptive după potrivirile din primele zece poziții",
}

_BASE = ("conditional_set_lr", "pairs_55", "multiscale", "consensus")


def _rank(cost):
    """Lower costs rank first. Use the same tie rule as the individual models."""
    return tuple(rank_by_score(dict(enumerate((-cost).tolist(), 1)), len(cost)))


def _positions(orders):
    """Invert one-based permutations to one-based positions indexed by ball."""
    return np.argsort(orders, axis=-1) + 1


def _adaptive(matrix, bounds, maximum, online, bayesian):
    """Update expert weights after observing the entire day, starting on day one.

    Give one vote per date. Each top-ten hit gains one point, with bonuses
    for 4+ and 5+. These are ranking rewards, never counts of paid wins.
    Use the cumulative frequency order as the third expert. Rebuilding it
    from prefix counts makes the forecast independent of the requested start.
    """
    starts = np.append(np.flatnonzero(bounds == np.arange(len(matrix))), len(matrix))
    counts = np.zeros(maximum, dtype=np.int64)
    credit = np.zeros(3)
    decay = 0.5 ** (1 / 52)
    orders = []
    for day, left in enumerate(starts):
        experts = np.array([online[left], bayesian[left], _rank(-counts)])
        positions = _positions(experts)
        # Exponential weights with fixed temperature, damped toward equal voting.
        weights = np.exp((credit - credit.max()) / 24)
        weights = 0.9 * weights / weights.sum() + 0.1 / len(credit)
        cost = (positions * weights[:, None]).sum(axis=0).round(10)
        right = starts[day + 1] if left < len(matrix) else left + 1
        orders.extend([_rank(cost)] * (right - left))
        if left == len(matrix):
            break
        drawn = matrix[left:right] - 1
        hits = (positions[:, drawn] <= 10).sum(axis=2)
        reward = hits + 3 * (hits >= 4) + 12 * (hits >= 5)
        credit = decay * credit + reward.mean(axis=1)
        np.add.at(counts, drawn, 1)
    return tuple(orders)


@lru_cache(maxsize=6)
def _models(data, width, maximum, cutoffs):
    matrix = np.frombuffer(data, dtype=np.int64).reshape(-1, width)
    bounds = np.frombuffer(cutoffs, dtype=np.int64)
    # This also validates every draw and the full partition into complete days.
    predictions = predictive_rankings(matrix, maximum, bounds, 0)
    online = tuple(map(tuple, predictions["online"]))
    bayesian = tuple(map(tuple, predictions["bayesian"]))
    return online, bayesian, _adaptive(matrix, bounds, maximum, online, bayesian)


@lru_cache(maxsize=8)
def _combine(data, width, maximum, cutoffs, start, base):
    online, bayesian, adaptive = _models(data, width, maximum, cutoffs)
    original = online[start:]
    x = _positions(original)
    y = _positions(bayesian[start:])
    patterns, pairs, scales, consensus = (
        _positions(np.frombuffer(raw, dtype=np.int64).reshape(-1, maximum)) for raw in base
    )
    # Fixed rank fusions compare positions rather than incompatible probabilities.
    # A geometric mean favors a high rank in either expert. Reciprocal ranks
    # concentrate weight near the front, while minimax penalizes disagreement.
    costs = {
        "online_patterns": 2 * x + patterns,
        "online_pairs": x * pairs,
        "online_multiscale": (-(1 / (6 + x) + 1 / (6 + scales))).round(12),
        "online_consensus": 2 * np.maximum(x, consensus) + np.minimum(x, consensus),
        "online_bayes": x + y,
    }
    return {"online": original,
            **{name: tuple(map(_rank, scores)) for name, scores in costs.items()},
            "online_adaptive": adaptive[start:]}


def hybrid_rankings(matrix, maximum, bounds, start, base):
    """One full order per observed draw from start and one for the following day.

    The caller supplies the corresponding daily base rankings. Cache keys
    include all observations, the entire date partition and each consumed
    base order. Public results are fresh lists, including on double days.
    """
    draws, dates = np.asarray(matrix), np.asarray(bounds)
    if (isinstance(maximum, bool) or not isinstance(maximum, Integral)
            or isinstance(start, bool) or not isinstance(start, Integral)
            or draws.ndim != 2 or draws.dtype.kind not in "iu"
            or not 1 <= draws.shape[1] < maximum or not 0 <= start <= len(draws)
            or dates.shape != (len(draws),) or (len(draws) and dates.dtype.kind not in "iu")
            or (start < len(draws) and dates[start] != start)):
        raise ValueError("Istoricul sau începutul zilei de validare este nevalid.")
    maximum, start = int(maximum), int(start)
    length = len(draws) - start + 1
    twins = np.flatnonzero(dates[start + 1:] == dates[start:-1])
    balls = np.arange(1, maximum + 1)
    encoded = []
    for key in _BASE:
        if key not in base:
            raise ValueError(f"Lipsește clasamentul de bază {key}.")
        orders = np.asarray(base[key])
        if (orders.shape != (length, maximum) or orders.dtype.kind not in "iu"
                or not np.all(np.sort(orders, axis=1) == balls)
                or not np.array_equal(orders[twins], orders[twins + 1])):
            raise ValueError(f"Clasamentul {key} este incomplet sau diferă în aceeași zi.")
        encoded.append(orders.astype(np.int64, copy=False).tobytes())
    result = _combine(draws.astype(np.int64, copy=False).tobytes(), draws.shape[1], maximum,
                      dates.astype(np.int64, copy=False).tobytes(), start, tuple(encoded))
    return {name: list(map(list, orders)) for name, orders in result.items()}

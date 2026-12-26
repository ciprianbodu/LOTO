"""Aggregate the ten existing main-urn rankings independently for each draw."""

from math import prod
from numbers import Integral

from loto_enterprise.core.ranking import rank_by_score


BLEND_NAMES = {
    "blend_borda": "Media rangurilor din zece clasamente",
    "blend_median": "Mediana rangurilor din zece clasamente",
    "blend_product": "Media geometrică a rangurilor din zece clasamente",
    "blend_pairs": "Media rangurilor din trei clasamente de perechi",
    "blend_frequency": "Media rangurilor din trei clasamente de frecvență",
}

_PAIRS = ("pairs_100", "pairs_55", "recent_pairs")
_FREQUENCY = ("frequency_100", "multiscale", "decay_104")
_METHODS = _PAIRS + _FREQUENCY + (
    "conditional_set_lr",
    "pairs_55_patterns",
    "transitions",
    "consensus",
)


def _positions(row, width):
    """Invert a permutation of the whole urn to one-based ranks."""
    if len(row) != width or not width:
        raise ValueError("Clasamentele trebuie să acopere aceeași urnă.")
    positions = [0] * (width + 1)
    for position, ball in enumerate(row, 1):
        if (
            isinstance(ball, bool)
            or not isinstance(ball, Integral)
            or not 1 <= ball <= width
            or positions[ball]
        ):
            raise ValueError("Clasamentul trebuie să conțină o dată fiecare număr.")
        positions[ball] = position
    return positions


def blended_rankings(base):
    """Return only the five new series, including the final next-draw row.

    Every score uses ranks from a single row. The rank sum gives equal weight
    to each vote, the median limits the effect of extreme votes and the
    geometric mean rewards high placements. Two subgroup means compare the
    frequency and pair methods separately across their three time scales.
    """
    if any(key not in base for key in _METHODS):
        raise ValueError("Lipsesc clasamente de bază pentru combinarea rangurilor.")
    result = {key: [] for key in BLEND_NAMES}
    width = None
    for rows in zip(*(base[key] for key in _METHODS), strict=True):
        if width is None:
            width = len(rows[0])
        ranks = {k: _positions(row, width) for k, row in zip(_METHODS, rows)}
        scores = {key: {} for key in BLEND_NAMES}
        for ball in range(1, width + 1):
            values = sorted(order[ball] for order in ranks.values())
            # Lower ranks win. Omit constant divisors and the monotone tenth
            # root so that all five comparisons and ties use exact integers.
            scores["blend_borda"][ball] = -sum(values)
            scores["blend_median"][ball] = -(values[4] + values[5])
            scores["blend_product"][ball] = -prod(values)
            scores["blend_pairs"][ball] = -sum(ranks[k][ball] for k in _PAIRS)
            scores["blend_frequency"][ball] = -sum(ranks[k][ball] for k in _FREQUENCY)
        for key, points in scores.items():
            result[key].append(rank_by_score(points, width))
    return result

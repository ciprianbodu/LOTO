"""Independent rank formulas and chronological isolation for LR blends."""

from copy import deepcopy
from math import prod
from random import Random
from statistics import median

import pytest

from loto_enterprise.core.lr_blend import BLEND_NAMES, blended_rankings


METHODS = (
    "conditional_set_lr",
    "pairs_100",
    "pairs_55",
    "frequency_100",
    "multiscale",
    "pairs_55_patterns",
    "decay_104",
    "transitions",
    "consensus",
    "recent_pairs",
)


def _series(width, count=4):
    rng = Random(540)
    return {
        method: [rng.sample(range(1, width + 1), width) for _ in range(count)]
        for method in METHODS
    }


def _costs(base, day, ball):
    ranks = {k: base[k][day].index(ball) + 1 for k in METHODS}
    return {
        "blend_borda": sum(ranks.values()),
        "blend_median": median(ranks.values()),
        "blend_product": prod(ranks.values()),
        "blend_pairs": ranks["pairs_100"] + ranks["pairs_55"] + ranks["recent_pairs"],
        "blend_frequency": (
            ranks["frequency_100"] + ranks["multiscale"] + ranks["decay_104"]
        ),
    }


@pytest.mark.parametrize("width", [40, 45, 49])
def test_each_blend_and_next_draw_match_direct_ranks(width):
    base = _series(width)
    base["conditional_set_lr"] = tuple(map(tuple, base["conditional_set_lr"]))
    saved = deepcopy(base)
    result = blended_rankings(base)
    assert base == saved
    assert list(result) == list(BLEND_NAMES)
    assert set(result).isdisjoint(base)
    for day in range(4):
        costs = {n: _costs(base, day, n) for n in range(1, width + 1)}
        assert set(result) == set(costs[1])
        for method, rankings in result.items():
            assert len(rankings) == 4
            assert rankings[day] == sorted(costs, key=lambda n: (costs[n][method], -n))


def test_a_row_uses_neither_other_days_nor_previously_computed_blends():
    base = _series(49)
    for rows in base.values():
        rows[2] = rows[1].copy()
    full = blended_rankings(base)
    assert blended_rankings({**full, **dict(reversed(base.items()))}) == full
    for i in range(4):
        isolated = blended_rankings({k: [rows[i]] for k, rows in base.items()})
        for method, rankings in full.items():
            assert rankings[i] == isolated[method][0]
            assert rankings[1] == rankings[2]
            assert rankings[1] is not rankings[2]


def test_equal_scores_prefer_larger_labels():
    base = {k: [[1, 2, 3] if i < 5 else [3, 2, 1]] for i, k in enumerate(METHODS)}
    result = blended_rankings(base)
    assert result["blend_borda"] == [[3, 2, 1]]
    assert result["blend_median"] == [[3, 2, 1]]
    assert result["blend_product"] == [[3, 1, 2]]


@pytest.mark.parametrize(
    "bad",
    [[1, 1, 3], [0, 2, 3], [1, 2, 4], [True, 2, 3], [1.0, 2, 3], [1, 2], []],
)
def test_incomplete_or_invalid_permutation(bad):
    base = _series(3)
    base["consensus"][-1] = bad
    with pytest.raises(ValueError):
        blended_rankings(base)


def test_missing_method_or_unaligned_dates():
    base = _series(3)
    base["multiscale"].pop()
    with pytest.raises(ValueError):
        blended_rankings(base)
    del base["multiscale"]
    with pytest.raises(ValueError):
        blended_rankings(base)

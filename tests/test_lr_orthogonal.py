"""Verify packing restrictions and exact main-urn event counts."""

from itertools import combinations
from math import comb
from random import Random

import numpy as np
import pytest

from covering.lr_orthogonal import orthogonal_rows
from covering.lr_simple_rows import simple_rows
from loto_enterprise.core.lr_joint_selection import covered


GAMES = (("6/49", 49, 6, 6, 3, 130), ("5/40", 40, 5, 6, 4, 918),
         ("joker", 45, 5, 5, 2, 115))


def _assert_design(rows, size, pick, zones, limit, order):
    assert isinstance(rows, tuple)
    assert len(rows) == len(set(rows)) == limit
    subsets = set()
    for i, row in enumerate(rows):
        if i % zones == 0:
            ticket = set()
        assert tuple(sorted(set(row))) == row
        assert len(row) == pick
        assert all(type(v) is int and 1 <= v <= size for v in row)
        assert all(b - a > 2 for a, b in zip(row, row[2:]))
        assert ticket.isdisjoint(row)
        ticket.update(row)
        subsets.update(combinations(row, order))
    # No overlap at order 4 (or 3 for Joker), hence this also holds for every prefix.
    assert len(subsets) == limit * comb(pick, order)


@pytest.mark.parametrize("game,size,pick,draw,zones,limit", GAMES)
def test_all_slips_and_prefixes(game, size, pick, draw, zones, limit):
    rng = Random(107)
    ranking = list(range(1, size + 1))
    for _ in range(10):
        original = ranking.copy()
        rows = orthogonal_rows(game, ranking, limit)
        assert ranking == original
        _assert_design(rows, size, pick, zones, limit, 3 if game == "joker" else 4)
        for n in (1, zones - 1, zones, zones + 1, limit // 2, limit - 1):
            assert orthogonal_rows(game, np.asarray(ranking), np.int64(n)) == rows[:n]
        rng.shuffle(ranking)


@pytest.mark.parametrize("game,size,pick,draw,zones,limit", GAMES)
def test_draw_counts_and_balanced_reference(game, size, pick, draw, zones, limit):
    ranking = list(range(1, size + 1))
    for seed in range(3):
        packed = orthogonal_rows(game, ranking, limit)
        balanced = simple_rows(game, ranking, limit)
        four = covered(game, packed, 4)
        five = covered(game, packed, 5)
        assert five == limit * sum(comb(pick, k) * comb(size - pick, draw - k)
                                   for k in range(5, pick + 1))
        if game == "joker":
            assert four == limit * (1 + pick * (size - pick))
        assert five >= covered(game, balanced, 5)
        assert four > covered(game, balanced, 4)
        Random(seed).shuffle(ranking)


def test_separate_runs_in_first_zone_require_multiple_replacements():
    ranking = list(range(1, 50))
    ranking[:18] = [1, 4, 5, 2, 6, 7, 3, 8, 9, 10, 13, 14, 11, 15, 16, 12, 17, 18]
    rows = orthogonal_rows("6/49", ranking, 130)
    _assert_design(rows, 49, 6, 3, 130, 4)
    assert len(set(rows[0]) & {1, 2, 3, 10, 11, 12}) <= 4
    assert orthogonal_rows("6/49", ranking, 1) == rows[:1]


@pytest.mark.parametrize("game,size,pick,draw,zones,limit", GAMES)
def test_invalid_inputs(game, size, pick, draw, zones, limit):
    ranking = list(range(1, size + 1))
    for count in (True, 1.0, 0, -1, limit + 1):
        with pytest.raises(ValueError):
            orthogonal_rows(game, ranking, count)
    for bad in (ranking[1:], [1] * size, [True, *ranking[1:]], [1.0, *ranking[1:]],
                [0, *ranking[1:]], [size + 1, *ranking[1:]]):
        with pytest.raises(ValueError):
            orthogonal_rows(game, bad, 1)
    with pytest.raises(ValueError):
        orthogonal_rows("unknown", ranking, 1)

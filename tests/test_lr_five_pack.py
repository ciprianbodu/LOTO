"""Check reserve replacements against direct counts and the paid-row contract."""

from itertools import combinations
from math import comb
from random import Random

import numpy as np
import pytest

from covering.lr_five_pack import _joint_four, optimize_rows
from covering.lr_simple_rows import simple_rows
from loto_enterprise.core.lr_joint_selection import covered


GAMES = [("6/49", 49, 6, 6, 3), ("5/40", 40, 5, 6, 4), ("joker", 45, 5, 5, 2)]


@pytest.mark.parametrize("game,maximum,pick,draw,zones", GAMES)
def test_four_cost_matches_enumeration(game, maximum, pick, draw, zones):
    # Enumerate just the events hitting the first row at 4+.
    first, rest = range(pick), range(pick, maximum)
    wins = [set(a + b) for n in range(4, pick + 1)
            for a in combinations(first, n) for b in combinations(rest, draw - n)]
    for shared in range(pick):
        other = set(range(pick - shared, 2 * pick - shared))
        actual = sum(len(other & event) >= 4 for event in wins)
        assert _joint_four(maximum, pick, draw, shared) == actual


@pytest.mark.parametrize("game,maximum,pick,draw,zones", GAMES)
@pytest.mark.parametrize("count", (1, 7, 27, 119, 160, 161, 917, 930))
def test_preserves_valid_partial_and_full_slips(game, maximum, pick, draw, zones, count):
    ranking = Random(107 + count).sample(range(1, maximum + 1), maximum)
    initial = simple_rows(game, ranking, count)
    mutable = list(map(list, initial))
    saved_ranking = ranking.copy()
    result = optimize_rows(game, mutable, ranking)
    assert mutable == list(map(list, initial))
    assert saved_ranking == ranking
    assert optimize_rows(game, np.asarray(initial), np.asarray(ranking)) == result
    assert len(result) == len(set(result)) == count
    for start in range(0, count, zones):
        group = result[start:start + zones]
        assert len({n for row in group for n in row}) == len(group) * pick
    for row in result:
        assert tuple(sorted(set(row))) == row and len(row) == pick
        assert all(type(ball) is int and 1 <= ball <= maximum for ball in row)
        assert all(c - a > 2 for a, c in zip(row, row[2:]))
    assert covered(game, result, 5) >= covered(game, initial, 5)
    assert covered(game, result, 4) >= covered(game, initial, 4)


@pytest.mark.parametrize("game,maximum,pick,draw,zones", GAMES)
def test_reaches_distinct_five_draw_bound_for_reference_packages(game, maximum, pick, draw, zones):
    n = {"6/49": 129, "5/40": 918, "joker": 114}[game]
    ranks = Random(0).sample(range(1, maximum + 1), maximum)
    rows = simple_rows(game, ranks, n)
    result = optimize_rows(game, rows, ranks)
    bound = n * sum(comb(pick, k) * comb(maximum - pick, draw - k) for k in range(5, pick + 1))
    assert covered(game, result, 5) == bound
    assert covered(game, result, 4) > covered(game, rows, 4)
    if game != "joker":
        assert covered(game, rows, 5) < bound
    # For these packages no pair of rows retains four common numbers.
    fours = {sub for row in result for sub in combinations(row, 4)}
    assert len(fours) == n * comb(pick, 4)


@pytest.mark.parametrize("bad", [
    [], [[1, 2, 4, 6]], [[1, 2, 3, 5, 8]], [[1, 2, 4, 6, 46]],
    [[1, 2, 4, 6, 8], [1, 2, 4, 6, 8]], [[1, 2, 4, 6, 8], [2, 3, 7, 9, 12]],
    [[1, 2, 4, 8, 6]], [[1, 2, 4, 6, 6]], [[1, 2, 4, 6, 7.5]], [[True, 2, 4, 6, 7]],
])
def test_bad_row_cannot_enter_package(bad):
    with pytest.raises(ValueError):
        optimize_rows("joker", bad, range(1, 46))


def test_invalid_ranking_or_game():
    for game, ranking in (("bad", range(1, 46)), ("joker", range(1, 45)),
                          ("joker", [1] * 45), ("joker", [True, *range(2, 46)])):
        with pytest.raises(ValueError):
            optimize_rows(game, [(1, 2, 5, 8, 9)], ranking)


def test_two_slips_sharing_a_five_subset():
    rows = [(1, 3, 5, 7, 9, 11), (2, 4, 6, 8, 10, 12),
            (21, 23, 25, 27, 29, 31), (1, 3, 5, 7, 9, 13)]
    result = optimize_rows("6/49", rows, range(1, 50))
    assert covered("6/49", rows, 5) == 987
    assert covered("6/49", result, 5) == 4 * (1 + 6 * 43)

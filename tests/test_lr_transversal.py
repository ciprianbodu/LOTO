from itertools import chain, combinations
from math import comb
from random import Random

import pytest

from covering.lr_transversal import transversal_rows


GAMES = (("5/40", 40, 5, 4, 64, 512), ("6/49", 49, 6, 3, 42, 294),
         ("joker", 45, 5, 2, 72, 648))


@pytest.mark.parametrize("game,maximum,pick,zones,linear,quadratic", GAMES)
def test_transversal_rows(game, maximum, pick, zones, linear, quadratic):
    labels = list(range(1, maximum + 1))
    rng = Random(540)
    for ranking in (labels, labels[::-1], *(rng.sample(labels, maximum) for _ in range(15))):
        original = ranking.copy()
        rows = transversal_rows(game, ranking, 930)
        assert len(rows) == len(set(rows)) == 930
        assert set(chain.from_iterable(rows)) == set(labels)
        for row in rows:
            assert len(row) == pick and row == tuple(sorted(set(row)))
            assert not any(c == a+2 for a, c in zip(row, row[2:]))
        for i in range(0, 930, zones):
            ticket = rows[i:i+zones]
            assert len(set(chain.from_iterable(ticket))) == pick*len(ticket)
        for n in (1, zones-1, zones, 10, 12, 118, 130, 513, 642, 911, 929):
            assert rows[:n] == transversal_rows(game, ranking, n)
        for n, k in ((linear, 2), (quadratic, 3), (930, 4)):
            blocks = {sub for row in rows[:n] for sub in combinations(row, k)}
            assert len(blocks) == n*comb(pick, k)
        assert ranking == original


@pytest.mark.parametrize("game,maximum,pick,zones,linear,quadratic", GAMES)
def test_linear_part_achieves_four_plus_bound(game, maximum, pick, zones, linear, quadratic):
    from loto_enterprise.core.lr_simple_auto import four_plus_coverage

    n = quadratic if game == "joker" else linear
    drawn = 5 if game == "joker" else 6
    rows = transversal_rows(game, range(1, maximum + 1), n)
    covered, total = four_plus_coverage(game, rows)
    per_row = sum(comb(pick, k)*comb(maximum-pick, drawn-k) for k in range(4, pick+1))
    assert covered == n*per_row and total == comb(maximum, drawn)


def test_transversal_limit():
    for invalid in (0, 931):
        with pytest.raises(ValueError):
            transversal_rows("5/40", range(1, 41), invalid)

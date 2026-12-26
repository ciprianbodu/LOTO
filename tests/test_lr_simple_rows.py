"""Simple LR rows, including incomplete last tickets and the two 6/49 legacy layouts."""

from collections import Counter
from itertools import chain
from random import Random

import numpy as np
import pytest

from covering.diverse_649 import diverse_rows
from covering.lr_simple_rows import simple_rows


GAMES = (("6/49", 49, 6, 3, 29), ("5/40", 40, 5, 4, 29), ("joker", 45, 5, 2, 24))


def _assert_rows(rows, size, eligible, pick, zones):
    assert isinstance(rows, tuple)
    assert len(rows) == len(set(rows)) == size
    for row in rows:
        assert len(row) == pick and row == tuple(sorted(set(row)))
        assert all(type(n) is int and n in eligible for n in row)
        assert not any(c == a + 2 for a, c in zip(row, row[2:]))
    for i in range(0, size, zones):
        group = rows[i:i + zones]
        assert len(set(chain.from_iterable(group))) == pick * len(group)


@pytest.mark.parametrize("game,maximum,pick,zones,focused", GAMES)
@pytest.mark.parametrize("layout", ["balanced", "focused"])
def test_row_prefix_and_distribution(game, maximum, pick, zones, focused, layout):
    rng = Random(20261221)
    labels = list(range(1, maximum + 1))
    # Force runs throughout all the rows in the first physical ticket.
    adversarial = labels.copy()
    for i in range(zones):
        adversarial[i:pick * zones:zones] = labels[i * pick:(i + 1) * pick]
    for ranking in (labels, labels[::-1], adversarial, *(rng.sample(labels, maximum) for _ in range(9))):
        original = ranking.copy()
        expected = ranking if layout == "balanced" else ranking[:focused]
        full = simple_rows(game, ranking, 930, layout=layout)
        _assert_rows(full, 930, set(expected), pick, zones)
        appearances = Counter(chain.from_iterable(full))
        assert set(appearances) == set(expected)
        boundary = len(expected) // 4
        top = sum(appearances[n] for n in expected[:boundary])
        assert top * len(expected) > boundary * pick * len(full)
        for size in (1, zones - 1, zones, zones + 1, 10, 12, 118, 243, 732, 929):
            subset = simple_rows(game, np.asarray(ranking), np.int64(size), layout=layout)
            assert subset == full[:size]
        assert ranking == original


@pytest.mark.parametrize("game,maximum,pick,zones,focused", GAMES)
def test_default_and_count_limits(game, maximum, pick, zones, focused):
    ranking = list(range(1, maximum + 1))
    for size in (1, 2, 17, 930):
        assert simple_rows(game, ranking, size) == simple_rows(game, ranking, size, layout="balanced")
    for invalid in (-1, 0, 931, True, 1.0, "4", None):
        with pytest.raises(ValueError):
            simple_rows(game, ranking, invalid)
    for invalid in ([], ranking[:-1], ranking + [maximum + 1], ranking[:-1] + [1],
                    *[[n, *ranking[1:]] for n in (False, True, 1.0, "1", 0, maximum + 1)]):
        with pytest.raises(ValueError):
            simple_rows(game, invalid, 1)
    for layout in ("legacy", "columns", "other"):
        with pytest.raises(ValueError):
            simple_rows(game, ranking, 1, layout=layout)
    if game != "6/49":
        for layout in ("legacy", "columns"):
            with pytest.raises(ValueError):
                simple_rows(game, ranking, 10, layout=layout)


def test_legacy_and_column_placements_are_unchanged():
    from loto_enterprise.core.diverse_forecast_649 import _by_columns

    rng = Random(10)
    for _ in range(20):
        ranking = rng.sample(range(1, 50), 49)
        for size in (10, 12):
            assert simple_rows("6/49", ranking, size, layout="legacy") == diverse_rows(ranking, size)
        columns = simple_rows("6/49", ranking, 10, layout="columns")
        assert columns == diverse_rows(_by_columns(ranking), 10)
        assert all(len(set(chain.from_iterable(columns[i:i + 5]))) == 30 for i in (0, 5))
    with pytest.raises(ValueError):
        simple_rows("6/49", ranking, 12, layout="columns")
    with pytest.raises(ValueError):
        simple_rows("other", ranking, 1)

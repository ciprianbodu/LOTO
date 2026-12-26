"""Independent checks for 6/49 portfolios of twelve simple variants."""

from collections import Counter
from itertools import combinations
from math import comb
from random import Random

import numpy as np
import pytest

from covering.diverse_649 import coverage_counts, diverse_rows, simple_tickets
from loto_enterprise.core.ranking import longest_consecutive_run


def test_ranked_repeats_and_invariants_survive_run_repairs():
    rng = Random(649)
    labels = list(range(1, 50))
    # Place runs in both the shared and the single tier before repair.
    adversarial = labels.copy()
    for a, b in ((2, 12), (14, 46), (15, 47)):
        adversarial[a], adversarial[b] = adversarial[b], adversarial[a]
    for ranked in (labels, labels[::-1], adversarial, *(rng.sample(labels, 49) for _ in range(100))):
        original = ranked.copy()
        rows = diverse_rows(ranked)
        assert ranked == original
        assert rows == diverse_rows(tuple(ranked))
        assert len(rows) == 12
        assert Counter(x for row in rows for x in row) == Counter(ranked + ranked[:23])
        for row in rows:
            assert len(row) == 6 and row == tuple(sorted(set(row)))
            assert longest_consecutive_run(row) <= 2
        for i, j in combinations(range(12), 2):
            limit = 1 if i < 6 <= j else 0
            assert len(set(rows[i]) & set(rows[j])) <= limit


@pytest.mark.parametrize("invalid", [
    [], list(range(1, 49)), list(range(1, 51)), list(range(49)),
    *[[x, *range(2, 50)] for x in (2, 50, True, 1.0, "1")],
])
def test_reject_incomplete_or_invalid_ranking(invalid):
    with pytest.raises(ValueError):
        diverse_rows(invalid)


@pytest.mark.parametrize("size,three,four", [(12, 3_015_988, 165_648), (10, 2_547_540, 138_040)])
def test_histogram_agrees_with_every_draw(size, three, four):
    rows = diverse_rows(np.random.default_rng(42).permutation(np.arange(1, 50)), size)
    # Twelve base-eight digits store independent hit counters with no carries.
    masks = np.array([sum(1 << (3 * i) for i, row in enumerate(rows) if x in row)
                      for x in range(1, 50)], dtype=np.int64)
    keys = np.arange(1 << 18)
    best = np.maximum.reduce([(keys >> (3 * i)) & 7 for i in range(6)])
    triples = np.array(list(combinations(range(49), 3)))
    sums = masks[triples].sum(axis=1)
    histogram = np.zeros(7, dtype=np.int64)
    # Split each sorted draw at its third number and enumerate both halves.
    for middle in range(2, 46):
        draws = sums[triples[:, 2] == middle, None] + sums[triples[:, 0] > middle]
        hits = np.maximum(best[draws & ((1 << 18) - 1)], best[draws >> 18])
        histogram += np.bincount(hits.ravel(), minlength=7)
    assert sum(histogram) == comb(49, 6)
    assert tuple(histogram) == coverage_counts(size)
    assert sum(histogram[3:]) == three
    assert sum(histogram[4:]) == four


def test_ten_rows_share_only_the_top_eleven_and_never_repeat_within_a_slip():
    rng = Random(20261221)
    labels = list(range(1, 50))
    for ranking in (labels, labels[::-1], *(rng.sample(labels, 49) for _ in range(250))):
        tickets = simple_tickets(ranking, 10)
        assert list(map(len, tickets)) == [3, 2, 3, 2]
        rows = [z["numbers"] for ticket in tickets for z in ticket]
        assert Counter(n for row in rows for n in row) == Counter(ranking + ranking[:11])
        assert all(len(set(row)) == 6 and longest_consecutive_run(row) <= 2 for row in rows)
        assert all(len(set(a) & set(b)) <= 1 for a, b in combinations(rows, 2))
        for ticket in tickets:
            assert len({n for z in ticket for n in z["numbers"]}) == len(ticket) * 6
    with pytest.raises(ValueError):
        diverse_rows(labels, 11)

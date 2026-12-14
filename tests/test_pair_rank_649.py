from collections import Counter
from itertools import combinations

import numpy as np
import pytest

from covering.lr_pool_ranking import rank_lr_pool
from loto_enterprise.core.pair_rank_649 import PairRank649
from loto_enterprise.core.ranking import longest_consecutive_run, rank_by_score


FIRST = (1, 2, 3, 4, 5, 6)
SECOND = (1, 2, 10, 20, 30, 40)


def test_pair_ranking_matches_independent_full_prefix_recount():
    state = PairRank649()
    history = []
    for day in [[FIRST], [FIRST, SECOND], [SECOND], [(1, 49, 48, 47, 21, 22)]]:
        state.add_day(np.asarray(day))
        history.extend(day)
        counts = Counter(pair for row in history for pair in combinations(sorted(row), 2))
        scores = dict.fromkeys(range(1, 50), 0)
        for pair, count in counts.most_common():
            for n in pair:
                if not scores[n]:
                    scores[n] = count
        assert state.ranking() == rank_by_score(scores, 49)
        assert state.pool() == sorted(rank_lr_pool(scores, 9))
        assert longest_consecutive_run(state.pool()) <= 2
        assert state.leaders() == [
            (a, b, count) for count, a, b in
            sorted(((count, *pair) for pair, count in counts.items()), reverse=True)[:5]
        ]


def test_double_draws_count_separately_and_use_the_same_prior_prediction():
    state = PairRank649()
    state.add_day([FIRST])
    prior = state.ranking()
    state.add_day([SECOND, (1, 2, 11, 21, 31, 41)])
    assert prior[:6] == [6, 5, 4, 3, 2, 1]
    assert state.ranking()[:2] == [2, 1]
    assert state.leaders()[0] == (1, 2, 3)
    assert all(count == 1 for _, _, count in state.leaders()[1:])
    assert sorted(state.ranking()) == list(range(1, 50))


@pytest.mark.parametrize("invalid", [
    None, [], FIRST, [None], [FIRST[:5]], [(*FIRST, 7)], [FIRST, FIRST[::-1]],
    *[[(value, 2, 3, 4, 5, 6)] for value in (0, 50, 2, True, np.bool_(True), "1", 1.0, 1.7, np.nan, np.inf)],
])
def test_invalid_day_does_not_partially_update_counts(invalid):
    state = PairRank649()
    state.add_day([FIRST])
    prior = state.ranking(), state.leaders()
    with pytest.raises(ValueError):
        state.add_day([SECOND, *invalid] if invalid else invalid)
    assert (state.ranking(), state.leaders()) == prior


def test_empty_or_flat_history_does_not_rank_by_labels_alone():
    state = PairRank649()
    for operation in (state.ranking, state.pool, state.leaders):
        with pytest.raises(ValueError):
            operation()
    # Each ball occurs, and no pair occurs twice.
    state.add_day([range(a, a + 6) for a in range(1, 49, 6)])
    state.add_day([(1, 7, 13, 19, 25, 49)])
    with pytest.raises(ValueError):
        state.ranking()
    with pytest.raises(ValueError):
        state.pool()


def test_rolling_window_matches_rebuild_after_each_whole_day_expires():
    state = PairRank649()
    days = [[FIRST, SECOND], [FIRST], [FIRST, SECOND], [SECOND], [(1, 3, 5, 7, 9, 11)]]
    for day in days:
        state.add_day(day)
    while days:
        expired = days.pop(0)
        state.remove_day([row[::-1] for row in reversed(expired)])
        if days:
            rebuilt = PairRank649()
            for day in days:
                rebuilt.add_day(day)
            assert state.ranking() == rebuilt.ranking()
            assert state.pool() == rebuilt.pool()
            assert state.leaders() == rebuilt.leaders()
    for operation in (state.ranking, state.pool, state.leaders):
        with pytest.raises(ValueError):
            operation()


def test_remove_day_rejects_partial_or_missing_draw_groups_atomically():
    state = PairRank649()
    state.add_day([FIRST, SECOND])
    prior = state.ranking(), state.leaders()
    for invalid in [[FIRST], [SECOND, FIRST[:5]], [(1, 3, 5, 7, 9, 11)]]:
        with pytest.raises(ValueError):
            state.remove_day(invalid)
        assert (state.ranking(), state.leaders()) == prior
    state.remove_day([FIRST, SECOND])
    with pytest.raises(ValueError):
        state.remove_day([FIRST, SECOND])

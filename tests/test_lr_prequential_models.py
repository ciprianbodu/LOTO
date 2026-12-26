"""Synthetic tests only. No lottery archive or saved recommendation is used."""

from itertools import combinations

import numpy as np
import pytest

from loto_enterprise.benchmark.lr_prequential_models import (
    _EFFECTS, _bayesian, _online, _past_groups, predictive_rankings,
)
from loto_enterprise.benchmark.methods_compact import _daily_rates


def _sample(maximum, size, days=48):
    rng = np.random.default_rng(907)
    counts = np.where(np.arange(days) % 7 == 3, 2, 1)
    starts = np.repeat(counts.cumsum() - counts, counts)
    draws = rng.random((len(starts), maximum)).argsort(axis=1)[:, :size] + 1
    return draws, starts


@pytest.mark.parametrize("maximum,size", [(49, 6), (40, 6), (45, 5)])
def test_rankings_repeat_the_same_forecast_until_the_day_is_complete(maximum, size):
    draws, bounds = _sample(maximum, size)
    start = int(bounds[20])
    original = predictive_rankings(draws, maximum, bounds, start)
    assert set(original) == {"bayesian", "online"}
    # Both the order within a draw and the order of simultaneous draws are arbitrary.
    swapped = draws[:, ::-1].copy()
    twins = np.flatnonzero(np.diff(bounds) == 0)
    swapped[twins], swapped[twins + 1] = swapped[twins + 1], swapped[twins]
    assert original == predictive_rankings(swapped, maximum, bounds, start)
    assert original == predictive_rankings(draws, maximum, bounds, start)
    for orders in original.values():
        assert len(orders) == len(draws) - start + 1
        assert all(sorted(row) == list(range(1, maximum + 1)) for row in orders)
        assert all(type(ball) is int for row in orders for ball in row)
        for t in twins[twins >= start] - start:
            assert orders[t] == orders[t + 1] and orders[t] is not orders[t + 1]


def test_forecast_does_not_depend_on_future_or_evaluation_start():
    draws, bounds = _sample(20, 4)
    t = int(np.flatnonzero(np.diff(bounds) == 0)[3])
    start = int(bounds[9])
    complete = predictive_rankings(draws, 20, bounds, 0)
    partial = predictive_rankings(draws[:t], 20, bounds[:t], start)
    short = predictive_rankings(draws, 20, bounds, t)
    altered = draws.copy()
    altered[t:] = altered[t:] % 20 + 1
    changed = predictive_rankings(altered, 20, bounds, 0)
    last = predictive_rankings(draws, 20, bounds, len(draws))
    for name, orders in complete.items():
        assert partial[name] == orders[start:t + 1]
        assert short[name] == orders[t:]
        assert last[name] == orders[-1:]
        assert changed[name][:t + 2] == orders[:t + 2]
        assert changed[name][t + 2:] != orders[t + 2:]


def test_bayesian_matches_full_set_enumeration_with_a_double_day():
    draws = np.array([[1, 3], [1, 2], [4, 5], [2, 5], [1, 5], [1, 3], [1, 4]])
    starts = [0, 1, 3, 4, 5, 6, 7]
    rates, _ = _daily_rates(draws, 5, [0, 1, 1, 3, 4, 5, 6], all_days=True)
    groups, _ = _past_groups(rates, 2)
    result = _bayesian(groups, rates, np.diff(starts), 2)
    sets = list(combinations(range(1, 6), 2))
    hits = np.array([[i in row for i in range(1, 6)] for row in sets], float)
    weights = np.full(1 + groups.shape[1] * len(_EFFECTS), 0.5 / (groups.shape[1] * len(_EFFECTS)))
    weights[0] = 0.5
    for day, left in enumerate(starts):
        model = [np.full(len(sets), 1 / len(sets))]
        for group in groups[day]:
            for effect in _EFFECTS:
                likelihood = np.exp(effect * (hits @ group))
                model.append(likelihood / likelihood.sum())
        model = np.array(model)
        np.testing.assert_allclose(result[day], weights @ model @ hits, atol=1e-12, rtol=0)
        if left < len(draws):
            for draw in draws[left:starts[day + 1]]:
                weights *= model[:, sets.index(tuple(draw))]
            weights /= weights.sum()


def test_online_learns_both_repetition_and_avoidance_without_an_initial_bias():
    repeated = np.tile([1.0, 1.0, 0.0, 0.0], (100, 1))
    alternate = repeated.copy()
    alternate[1::2] = 1 - alternate[1::2]
    for rates in (repeated, alternate):
        _, gap = _past_groups(rates, 2)
        p = _online(rates, gap, 2)
        np.testing.assert_allclose(p[:2], 0.5)
        np.testing.assert_allclose(p.sum(axis=1), 2)
        assert (p > 0).all() and (p < 1).all()
        assert p[-1, 0] > p[-1, 2]
        assert p[-1] @ rates[-1] > 1 if rates is repeated else p[-1] @ rates[-1] < 1


def test_empty_history_yields_one_canonical_tie():
    result = predictive_rankings(np.empty((0, 2), int), 5, [], 0)
    assert list(result.values()) == [[[5, 4, 3, 2, 1]]] * 2


@pytest.mark.parametrize("draws,bounds,start", [
    ([[1, 2]], [0], True),
    ([[1, 2]], [0], -1),
    ([[1, 2]], [0], 2),
    ([[1, 2], [3, 4]], [0, 0], 1),
    ([[1, 2], [3, 4]], [0, 2], 0),
    ([[1, 1]], [0], 1),
    ([[1, 6]], [0], 1),
    ([[1, 1.5]], [0], 1),
])
def test_bad_input(draws, bounds, start):
    with pytest.raises(ValueError):
        predictive_rankings(draws, 5, bounds, start)

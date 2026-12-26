"""Verify the symbolic models on synthetic signals and strict historical prefixes."""

from pathlib import Path
import random

import numpy as np
import pandas as pd
import pytest

from loto_enterprise.core.history import training_cutoffs
from loto_enterprise.core.lr_symbolic import (
    _evaluate,
    _genetic,
    _graft,
    _symbolic,
    symbolic_rankings,
)


KEYS = {"symbolic_regression", "genetic_programming"}


@pytest.mark.parametrize("name, maximum, width", [
    ("loto_6_49", 49, 6), ("loto_5_40", 40, 6), ("joker", 45, 5),
])
def test_prequential_forecasts_are_independent_of_future_and_replay_start(name, maximum, width):
    frame = pd.read_csv(Path(__file__).resolve().parents[1] / "_ISTORIC" / f"{name}.csv")
    draws = frame[[f"n{i}" for i in range(1, width + 1)]].to_numpy(dtype=np.int64)
    bounds = np.asarray(training_cutoffs(frame))
    start = bounds[len(draws) - len(draws) // 10]
    result = symbolic_rankings(draws, maximum, bounds, start)
    assert set(result) == KEYS
    for rows in result.values():
        assert len(rows) == len(draws) - start + 1
        assert all(sorted(row) == list(range(1, maximum + 1)) for row in rows)
    pivot = bounds[(start + len(draws)) // 2]
    altered = draws.copy()
    altered[pivot:] = altered[pivot:] % maximum + 1
    alt = symbolic_rankings(altered, maximum, bounds, start)
    prefix = symbolic_rankings(draws[:pivot], maximum, bounds[:pivot], pivot)
    later = symbolic_rankings(draws, maximum, bounds, pivot)
    end = int(np.searchsorted(bounds, pivot, side="right")) - start
    for key in KEYS:
        assert result[key][pivot - start:] == later[key]
        assert result[key][pivot - start] == prefix[key][-1]
        assert result[key][:end] == alt[key][:end]


def test_short_history_and_duplicate_dates_at_refit_boundaries():
    rng = np.random.default_rng(42)
    data = np.array([rng.choice(12, 4, replace=False) + 1 for _ in range(74)])
    bounds = np.arange(len(data))
    bounds[9] = 8
    bounds[34] = 33
    original = data.copy()
    global_state = random.getstate()
    result = symbolic_rankings(data, 12, bounds, 1)
    assert result == symbolic_rankings(data, 12, bounds, 1)
    assert random.getstate() == global_state
    assert np.array_equal(data, original)
    for i in (1, 2, 7, 8, 10, 32, 33, 35, 65, 66, len(data)):
        before = symbolic_rankings(data[:i], 12, bounds[:i], i)
        for key in KEYS:
            assert before[key] == [result[key][i - 1]]
            if i in (8, 33):
                assert result[key][i - 1] == result[key][i]
                assert result[key][i - 1] is not result[key][i]
    reversed_draws = data.copy()
    reversed_draws[33:35] = data[33:35][::-1]
    assert result == symbolic_rankings(reversed_draws, 12, bounds, 1)


def test_symbolic_regression_learns_non_linear_interaction():
    x = np.random.default_rng(2026).normal(size=(8, 90, 20))
    target = x[2] * x[6] - 0.6 * x[3] ** 2
    target -= target.mean(axis=1, keepdims=True)
    predicted = _symbolic(x[:, :80], target[:80], x[:, 80:])
    predicted -= predicted.mean(axis=1, keepdims=True)
    assert np.corrcoef(predicted.ravel(), target[80:].ravel())[0, 1] > 0.99


def test_genetic_search_reacts_to_training_signal_and_uses_local_seed():
    x = np.random.default_rng(2026).normal(size=(8, 90, 20))
    predicted = []
    for i in (0, 5):
        target = x[i, :80] - x[i, :80].mean(axis=1, keepdims=True)
        scores = _genetic(x[:, :80], target, 80, x[:, 80:])
        predicted.append(scores)
        assert np.isfinite(scores).all()
        assert np.corrcoef(scores.ravel(), x[i, 80:].ravel())[0, 1] > 0.75
    assert not np.array_equal(*predicted)
    tree = ("+", 0, ("*", 1, 2))
    child = _graft(tree, (2, 1), ("/", 3, 4))
    assert tree == ("+", 0, ("*", 1, 2))
    np.testing.assert_allclose(_evaluate(child, x), x[0] + x[3] / (1 + abs(x[4])) * x[2])


@pytest.mark.parametrize("bounds, start", [
    ([0, 1, 1], 2), ([0, 1, 1], 0), ([0, 1, 1], True), ([0, 1, 1], 4),
    ([0, 1], 1), ([0, 1, 0], 1),
])
def test_requires_complete_ordered_days(bounds, start):
    with pytest.raises(ValueError):
        symbolic_rankings(np.array([[1, 2], [2, 3], [3, 4]]), 6, bounds, start)


def test_rejects_duplicate_and_unavailable_balls():
    for draw in ([2, 2], [1, 7], [0, 1]):
        with pytest.raises(ValueError):
            symbolic_rankings(np.array([[1, 2], draw]), 6, [0, 1], 1)

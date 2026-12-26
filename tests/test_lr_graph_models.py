"""Strict day boundaries, fixed-size conditional scores, and trained graph layers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loto_enterprise.core.history import training_cutoffs
from loto_enterprise.core.lr_graph_models import _DrawGraph, _PairMaxEnt, graph_rankings


@pytest.mark.parametrize("name,maximum,width", [
    ("loto_6_49", 49, 6), ("loto_5_40", 40, 6), ("joker", 45, 5),
])
def test_main_urn_prefixes(name, maximum, width):
    frame = pd.read_csv(Path(__file__).resolve().parents[1] / "_ISTORIC" / (name + ".csv"))
    cutoffs = np.asarray(training_cutoffs(frame))
    data = frame[[f"n{i + 1}" for i in range(width)]].to_numpy(dtype=np.int32)
    start = int(cutoffs[len(frame) - len(frame) // 10])
    out = graph_rankings(data, maximum, cutoffs, start)
    assert set(out) == {"pair_maxent", "graph_neural"}
    assert out["pair_maxent"] != out["graph_neural"]
    for rankings in out.values():
        assert len(rankings) == len(data) - start + 1
        assert all(sorted(row) == list(range(1, maximum + 1)) for row in rankings)
        for i in range(start, len(data)):
            if cutoffs[i] < i:
                assert rankings[i - start] == rankings[i - start - 1]
                assert rankings[i - start] is not rankings[i - start - 1]


def _sample():
    rng = np.random.default_rng(42)
    rows = np.array([rng.choice(12, size=5, replace=False) + 1 for _ in range(90)])
    cutoffs = np.arange(len(rows))
    cutoffs[[5, 37, 79]] -= 1
    return rows, cutoffs


def test_same_day_and_future_results_cannot_change_forecasts():
    rows, cutoffs = _sample()
    original = graph_rankings(rows, 12, cutoffs, 1)
    for stop in (1, 4, 36, 51, 78, 89, len(rows)):
        modified = rows.copy()
        modified[stop:] = modified[stop:] % 12 + 1
        altered = graph_rankings(modified, 12, cutoffs, 1)
        prefix = graph_rankings(rows[:stop], 12, cutoffs[:stop], stop)
        end = np.searchsorted(cutoffs, stop, side="right") - 1 if stop < len(rows) else stop
        for key in original:
            assert original[key][:end] == altered[key][:end]
            assert original[key][stop - 1] == prefix[key][0]
    assert graph_rankings(rows, 12, cutoffs, 1) == original


def test_unordered_draws_and_equal_day_weight():
    rows, cutoffs = _sample()
    out = graph_rankings(rows, 12, cutoffs, 2)
    assert graph_rankings(rows[:, ::-1], 12, cutoffs, 2) == out
    swapped = rows.copy()
    swapped[[36, 37]] = rows[[37, 36]]
    assert graph_rankings(swapped, 12, cutoffs, 2) == out
    rows = rows[:4]
    # Two equal results on each date should have the same unit weight as one.
    a = graph_rankings(rows, 12, np.arange(4), 4)
    b = graph_rankings(np.repeat(rows, 2, axis=0), 12, np.repeat(2 * np.arange(4), 2), 8)
    assert a == b


def test_one_complete_day_and_canonical_ties():
    out = graph_rankings(np.array([[1, 3, 5]]), 6, [0], 1)
    for order, in out.values():
        assert sorted(order) == list(range(1, 7))
        for group in ({1, 3, 5}, {2, 4, 6}):
            assert [v for v in order if v in group] == sorted(group, reverse=True)


@pytest.mark.parametrize("data, bounds, start", [
    ([[1, 2], [1, 3]], [0, 0], 1),
    ([[1, 2]], [0], True),
    ([[1, 2]], [0], 0),
    ([[1, 1]], [0], 1),
    ([[1, 6]], [0], 1),
    ([[1]], [0], 1),
    ([[1, 2]], [1], 1),
    ([[1, 2]], [0], 2),
    ([[1.5, 2.5]], [0], 1),
])
def test_bad_inputs(data, bounds, start):
    with pytest.raises(ValueError):
        graph_rankings(data, 5, bounds, start)


def test_pair_gradient_matches_enumerated_conditional_likelihood():
    """Differentiate all unary and unordered pair coefficients independently."""
    rng = np.random.default_rng(7)
    model = _PairMaxEnt(6, 3)
    model.field[:] = rng.normal(size=6)
    upper = np.triu(rng.normal(size=(6, 6)), 1)
    model.coupling[:] = upper + upper.T
    block = np.array([[0, 3, 4], [2, 3, 5]])
    h, J = model.field.copy(), model.coupling.copy()

    def objective():
        terms = []
        for draw in block:
            for hidden in draw:
                context = set(draw) - {hidden}
                weights = {
                    i: np.exp(h[i] + sum(J[i, j] for j in context))
                    for i in set(range(6)) - context
                }
                terms.append(np.log(weights[hidden] / sum(weights.values())))
        return np.mean(terms)

    model.observe(block)
    assert np.array_equal(model.coupling.T, model.coupling)
    assert np.all(model.coupling.diagonal() == 0)
    eps = 1e-5
    for i in range(6):
        h[i] += eps
        high = objective()
        h[i] -= 2 * eps
        low = objective()
        h[i] += eps
        actual = (model.field[i] - .998 * h[i]) / .20
        assert actual == pytest.approx((high - low) / (2 * eps), abs=1e-8)
        for j in range(i):
            J[i, j] += eps
            J[j, i] += eps
            high = objective()
            J[i, j] -= 2 * eps
            J[j, i] -= 2 * eps
            low = objective()
            J[i, j] += eps
            J[j, i] += eps
            actual = (model.coupling[i, j] - .996 * J[i, j]) / .11
            assert actual == pytest.approx((high - low) / (2 * eps), abs=1e-8)


def test_graph_messages_and_backpropagation():
    model = _DrawGraph(8, 3)
    for draw in ([0, 2, 3], [0, 2, 7], [1, 5, 6], [0, 4, 7]):
        target = np.zeros(8)
        target[list(draw)] = 1
        model.observe(target[None, :], target)
    target = np.array([1., 0, 1, 0, 1, 0, 0, 0])
    x, _, logits = model.forward()
    assert np.any(x[:, 3:6])
    no_messages = x.copy()
    no_messages[:, 3:6] = 0
    assert not np.allclose(logits, model.offset + np.tanh(no_messages @ model.kernel) @ model.readout)

    def loss():
        logits = model.forward()[2]
        return np.mean(np.logaddexp(0., logits) - target * logits)

    eps = 1e-5
    checks = []
    for weight, key in [(model.kernel, (0, 2)), (model.kernel, (3, 1)), (model.readout, 4)]:
        initial = weight[key]
        weight[key] = initial + eps
        high = loss()
        weight[key] = initial - eps
        low = loss()
        weight[key] = initial
        gradient = (high - low) / (2 * eps)
        assert abs(gradient) > 1e-8
        checks.append((weight, key, initial * .9998 - .30 * gradient))
    model.observe(target[None, :], target)
    for weight, key, expected in checks:
        assert weight[key] == pytest.approx(expected, abs=1e-8)

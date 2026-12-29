"""Regression cases for identifying distinct Joker draws across budgets."""

import pytest

from loto_enterprise.core import lr_joker_distinct as distinct
from loto_enterprise.core.lr_blend import _METHODS
from loto_enterprise.core.lr_fusion import combine
from loto_enterprise.core.lr_joint_selection import covered

FIT = ["consensus", "recent_pairs", 1, "diverse"]


def test_repeated_tariffs_or_other_winning_budgets_are_not_new():
    before = [4, 3, 2]
    after = [5, 5, 4]
    assert distinct.additions(before, after, [5, 3, 4], 3) == {1}
    assert not distinct.additions(before, after, [5, 5, 4], 3)


def test_same_day_is_two_draws_and_one_forecast():
    assert distinct.additions([1, 1], [5, 5], [4, 2], 2) == {0, 1}


@pytest.mark.parametrize("old,new", [([4, 1], [3, 5]), ([5, 1], [4, 5]), ([4, 5], [5, 3])])
def test_cannot_trade_a_previous_success_for_another(old, new):
    assert not distinct.additions(old, new, old, 2)


def test_alignment_when_history_slides():
    # The first benchmark draw has left the window. The final two are unknown.
    assert distinct.additions([2] * 4, [5] * 4, [4, 5, 3], 2) == {1}
    assert distinct.additions([2] * 4, [5] * 4, [4, 5, 3], 4) == {1, 3}
    assert not distinct.additions([2] * 4, [5] * 4, [4, 5, 3], 0)


def ranks():
    odd_first = [*range(1, 46, 2), *range(2, 46, 2)]
    return {key: [odd_first[:] for _ in range(5)] for key in _METHODS}


def test_rankings_only_from_the_previous_day(monkeypatch):
    monkeypatch.setattr(distinct, "WINDOW", 1)
    days = [0, 1, 1, 3]
    inputs = ranks()
    baseline, projected, route = distinct.projections(inputs, days, 24, FIT)
    assert baseline[0] == projected[0] and route[0] is None
    assert route[1] and route[1] == route[2]
    assert sorted(route[1]["anchor"]) == list(projected[1][1])
    for values in inputs.values():
        values[2].reverse()
        values[3].reverse()
        values[4].reverse()
    other = distinct.projections(inputs, days, 24, FIT)
    for x, y in zip((baseline, projected, route), other):
        assert x[:3] == y[:3]
    assert route[-1] != other[2][-1]


@pytest.mark.parametrize(
    "fit",
    [
        [],
        ["consensus", "recent_pairs", True, "close"],
        ["consensus", "recent_pairs", 14, "diverse"],
        ["consensus", "recent_pairs", -1, "diverse"],
        ["consensus", "unknown", 0, "diverse"],
        ["consensus", "recent_pairs", 1, "unknown"],
    ],
)
def test_invalid_replay_recipe(fit):
    with pytest.raises(ValueError):
        distinct.projections(ranks(), [0, 1, 2, 3], 24, fit)


def test_unordered_days():
    with pytest.raises(ValueError):
        distinct.projections(ranks(), [0, 2, 1, 3], 24, FIT)


def test_transfer_geometry_and_duplicate():
    rows = [(1, 4, 7, 10, 13), (2, 5, 8, 11, 14), (3, 6, 9, 12, 15)]
    spec = dict(version=4, rule="diverse", anchor=[2, 9, 14, 25, 40])
    new = combine("joker", rows, spec)
    assert new != rows and len(set(new)) == len(rows)
    assert all(covered("joker", new, k) >= covered("joker", rows, k) for k in (4, 5))
    assert combine("joker", new, spec) == new
    with pytest.raises(ValueError):
        combine("joker", rows, dict(spec, anchor=[1, 2, 3, 10, 20]))
    with pytest.raises(ValueError):
        combine("5/40", rows, spec)

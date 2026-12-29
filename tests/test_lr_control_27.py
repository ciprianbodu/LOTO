"""Control data may veto a proposal but cannot select another candidate."""
from unittest.mock import MagicMock

import numpy as np
import pytest

from loto_enterprise.core.lr_chrono import prefix_test
from loto_enterprise.core.lr_joint_selection import covered
from loto_enterprise.core.lr_residual import compare_residual, residual_orders


def test_all_origins_equal_cold_replay_with_a_double_draw():
    rng = np.random.default_rng(42)
    matrix = np.array([rng.choice(np.arange(1, 46), 5, replace=False) for _ in range(28)])
    bounds = np.arange(len(matrix))
    bounds[16] = 15
    full = residual_orders(matrix, bounds, 45, 10)
    for end in [10, 11, 12, 14, 15, 17, 18, len(matrix)]:
        assert full[:end - 10 + 1] == residual_orders(matrix[:end], bounds[:end], 45, 10)
    assert full[5] == full[6]
    matrix[15:] = 46 - matrix[15:]
    assert full[:7] == residual_orders(matrix, bounds, 45, 10)[:7]
    assert all(sorted(row) == list(range(1, 46)) for row in full)
    with pytest.raises(ValueError):
        residual_orders(matrix, bounds, 45, 16)
    bounds[16] = 12
    with pytest.raises(ValueError):
        residual_orders(matrix, bounds, 45, 10)


@pytest.mark.parametrize("old,new,expected", [
    ([50, 5], [49, 6], "base"), ([50, 5], [51, 4], "base"),
    ([50, 5], [50, 6], "new"), ([50, 5], [50, 5], "base"),
])
def test_held_out_draws_never_nominate(old, new, expected):
    cal = dict(evaluated=6, reference="base", selected="new",
               previous_counts=old, selected_counts=new, previous_hits=[4, 1], selected_hits=[4, 0])
    for after in ([5, 5], [0, 0]):
        assert prefix_test(cal, [4, 0], after)["selected"] == expected


def fixture_case(after, lose=False):
    paid = [(1, 2, 3, 4, 5), (6, 7, 8, 9, 10)]
    counts = [covered("joker", paid, k) for k in (4, 5)]
    anchor = [4, 0, 0, 0, 0, 0, 4, 0]
    old = dict(selected="installed", selected_series=anchor, selected_counts=counts,
               selected_hits=[2, 0], evaluated=8, control_start=4, recent_start=6,
               previous_validation=dict(calibration=dict(selected="earlier"), selected_series=[4, 0]),
               prefix_test=dict(start=6), validation=dict(frozen=True))
    def rows(k, pos):
        return paid if k == "first" and (pos == 6 or not lose) else paid[:1]
    result = compare_residual("joker", old, {"first": [4, 0, 0, 0, 0, 0, *after],
                                           "perfect_late": [5]*8}, rows)
    return old, result


def test_residual_requires_both_historical_and_held_out_floors():
    old, yes = fixture_case([5, 0])
    assert yes["selected"] == "first" and yes["residual_test"]["promoted"]
    assert yes["selected_hits"] == [2, 1]
    assert old["selected"] == "installed"
    assert yes["residual_test"]["earlier_validation"] == old["validation"]
    for end, loss in (([0, 0], False), ([4, 4], False), ([5, 0], True)):
        old, no = fixture_case(end, loss)
        assert no["selected"] == old["selected"]
        assert not no["residual_test"]["promoted"]
        assert no["residual_test"]["validation"]["calibration"] == yes["validation"]["calibration"]


def test_held_out_gain_cannot_lower_active_history():
    old, _ = fixture_case([5, 0])
    rows = [(1, 2, 3, 4, 5), (6, 7, 8, 9, 10)]
    out = compare_residual("joker", old, {"alt": [0]*6 + [5, 0]}, lambda *args: rows)
    assert out["residual_test"]["qualified"] and not out["residual_test"]["promoted"]
    assert out["selected_series"] == old["selected_series"]


def test_labels_stay_stable_when_a_slip_is_activated(monkeypatch):
    import ui_lr_budget as screen
    whole = dict(rows=2, before=[1, 0], after=[1, 1])
    swap = dict(rows=2, before=[1, 0], after=[2, 0])
    calls = []
    monkeypatch.setattr(screen.ui, "label", lambda msg: calls.append(msg) or MagicMock())
    screen._show_chronological_checks(dict(chronological=dict(original_test=whole),validation=swap,
                                           dynamic_slips=dict(validation=swap,promoted=True)))
    assert any("Portofoliu integral" in x and "5+ 0 → 1" in x for x in calls)
    assert any("Schimb de bilet" in x and "4+ 1 → 2" in x for x in calls)
